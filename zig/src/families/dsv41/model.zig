//! One TP rank of DeepSeek-V4.1-Flash loaded for serving: the weights, kernels, caches and buffers the layer gate sets
//! up (layer_main.zig), for a pool of draft.max_streams streams (MultiDecoder's slots: each stream's window rings,
//! positional stores and drafter rings in its slot, its compressed rows in its extent of one shared plane), and the
//! primitives a lane round runs on them. Both ranks run the same primitives in the same order (lanes.zig sends them
//! to rank 1): a prompt's chunks into its stream's slot and extent (fill), one round over every stream's window and
//! the windows' taps absorbed (verify), and the drafter's batched pass (pass). Every primitive is the gates' own code
//! path (prompt.zig, round.zig, draft.zig) with no checks.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const rank_cache = @import("rank_cache.zig");
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const round = @import("round.zig");
const draft = @import("draft.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_aio = @import("engram_aio.zig");
const engram_cache = @import("engram_cache.zig");
const dense = @import("dense.zig");
const fitq_experts = @import("fitq_experts.zig");
const fitq_linear = @import("fitq_linear.zig");
const hin_tap = @import("hin_tap.zig");
const ops_mod = @import("ops.zig");
const exact = @import("exact.zig");
const blas = @import("blas.zig");
const comm_mod = @import("comm.zig");
const coll = @import("coll.zig");
const fan_mod = @import("fan.zig");
/// HIP builds: kernel sets from the AMD kit (CUDA builds never reference it).
const hip_load = @import("hip_load.zig");
const tri_aux = @import("tri_aux.zig");
const tri_hc = @import("tri_hc.zig");
const link = @import("link.zig");
const rdma = @import("rdma.zig");

/// What a served request may carry (ADAPTER.md D13): text, or text with images when the vision tower is opened. The
/// checkpoint's config.json is never changed: a text model keeps its vision_config and simply never opens the tower.
pub const Modalities = enum { text, text_image };
/// CUDA keeps serving images when the checkpoint has a tower; HIP serves text unless asked (TF_DS_MODALITIES).
pub const default_modalities: Modalities = if (gpu.backend == .cuda and gpu.features.vision) .text_image else .text;

/// Backend-specific state (NCCL on CUDA; AMD kit handle on HIP).
const Nccl = if (gpu.backend == .cuda) comm_mod.Comm else void;
const HipKit = if (gpu.backend == .hip) *gpu.Kit else void;

/// The served prompt chunk (TF_DS_PREFILL_CHUNK): a prompt runs in chunks that start at its multiples.
pub const chunk_rows = 2048;

/// The version of lanes.zig's frames, rank 0 to rank 1 (the handshake compares it): 2 since fill_chunk carries rank 0's
/// read-ahead plan; 3 since pass carries draft keys; 5 since a pass may pause; 6 fill_begin's pictures; 7 fill_resume.
pub const frame_protocol = 7;

/// The prompt chunk buffers' rows: one of prefill_chunk, or two halves when chunks split (TF_DS_PREFILL_SPLIT).
pub fn chunkCapsFor(split_min: usize, prefill_chunk: usize) [2]usize {
    return if (split_min > 0) .{ prefill_chunk / 2, prefill_chunk / 2 } else .{ prefill_chunk, 0 };
}

pub fn chunkCaps(split_min: usize) [2]usize {
    return chunkCapsFor(split_min, chunk_rows);
}

/// The most positions one stream reaches in a pool of `pool` (Options.context; 0: the pool), at most the pool.
pub fn contextCap(pool: usize, context: usize) error{BadPool}!usize {
    if (pool == 0) return error.BadPool;
    if (context == 0) return pool;
    if (context > pool) return error.BadPool;
    return context;
}

test "the context defaults to the pool and never exceeds it" {
    try std.testing.expectEqual(@as(usize, 8192), try contextCap(8192, 0));
    try std.testing.expectEqual(@as(usize, 1048527), try contextCap(2097152, 1048527));
    try std.testing.expectEqual(@as(usize, 8192), try contextCap(8192, 8192));
    try std.testing.expectError(error.BadPool, contextCap(8192, 8193));
    try std.testing.expectError(error.BadPool, contextCap(0, 0));
}
/// The pool's streams (--parallel 4).
pub const max_streams = draft.max_streams;
/// The pool's streams when unset (--parallel 4).
pub const max_streams_default = draft.default_streams;
/// The RDMA ring's slot (the served 4.25 MiB: a 16-row round's logits half fits).
pub const ring_bytes = 4456448;
/// A request's image tokens at most when unset (four pictures of a whole span).
pub const image_rows_default = 4096;
/// The least cap: one picture of a whole span (picture.zig).
pub const image_rows_min = 1024;
/// The largest cap (vision.md's --vision-image-tokens ceiling): 1280 MiB of device memory per rank.
pub const image_rows_max = 131072;

/// A request's image tokens at most, from TF_DS_IMAGE_TOKENS / --image-tokens (unset: image_rows_default); HIP only.
pub fn imageRowsFrom(v: ?[]const u8, hip: bool) error{ BadImageTokens, ImageTokensNeedHip }!usize {
    const t = v orelse return image_rows_default;
    if (!hip) return error.ImageTokensNeedHip;
    const n = std.fmt.parseInt(usize, t, 10) catch return error.BadImageTokens;
    if (n < image_rows_min or n > image_rows_max) return error.BadImageTokens;
    return n;
}

test "TF_DS_IMAGE_TOKENS: 4096 unless set, 1024 .. 131072, and only on HIP" {
    try std.testing.expectEqual(@as(usize, 4096), try imageRowsFrom(null, true));
    try std.testing.expectEqual(@as(usize, 4096), try imageRowsFrom(null, false));
    try std.testing.expectEqual(@as(usize, 32768), try imageRowsFrom("32768", true));
    try std.testing.expectEqual(@as(usize, 1024), try imageRowsFrom("1024", true));
    try std.testing.expectEqual(@as(usize, 65536), try imageRowsFrom("65536", true));
    try std.testing.expectEqual(@as(usize, 98304), try imageRowsFrom("98304", true));
    try std.testing.expectEqual(@as(usize, 131072), try imageRowsFrom("131072", true));
    for ([_][]const u8{ "1023", "131073", "0", "32k", "", "-4096" }) |v| try std.testing.expectError(error.BadImageTokens, imageRowsFrom(v, true));
    try std.testing.expectError(error.ImageTokensNeedHip, imageRowsFrom("32768", false));
}

pub const Options = struct {
    model_dir: []const u8, // config.json
    cache_dir: []const u8, // the lane's per-rank weight file (TF_DS_RANK_CACHE)
    kit_dir: []const u8, // a gate dir's layout: aot/, cubins/, rope-{plain,compressed}-{cos,sin}.f32, engram.json
    aot_dir: ?[]const u8 = null, // the recorded Triton set (aot.json and its cubins; null: kit_dir/aot)
    rank: u32,
    world: u32,
    master: [4]u8,
    port: u16,
    engram_dir: ?[]const u8 = null, // the Engram tables (none: a checkpoint without Engram layers)
    token_map: ?[]const u8 = null, // the compressed token map (the lane's JSON cache)
    pool: usize = 1 << 18, // positions of the streams' shared plane (their extents together)
    // one stream's most positions (--context; 0: the pool): the RoPE rows, chunk keys and context buckets
    context: usize = 0,
    drafts: bool = true, // load the DSpark drafter
    rdma_devices: ?[]const u8 = null, // the decode gathers over RDMA on these devices (comma separated), else NCCL: TP2's
    // ring (rdma.zig), or at world 4 the 2D split's decode-size exchanges over its rings (ring2d.zig)
    graphs: bool = false, // the rounds' stretches as CUDA graphs (round.Graphs)
    side: bool = false, // the mixes' side work on a stream of its own (round.Round.useSide)
    prefetch: bool = false, // the paced L2 prefetch (round.Round.usePrefetch)
    engram_aio: bool = false, // a round's Engram reads by Linux AIO on O_DIRECT (else the reader pool)
    phase_timer: bool = false, // usePhaseTimer may be called (lanes' --profile 2): a timed chunk runs its halves apart,
    // so the pair handshake compares it
    arena_bytes: usize = 0, // the device arena's first block (0: it grows from 256 MiB blocks as the buffers ask)
    round_rows: usize = round.default_rows, // a round's rows at most (TF_DS_ROUND_ROWS; the four-node lane's 48)
    streams: usize = draft.default_streams, // the pool's streams (--parallel; the four-node lane's 16)
    round_ms: ?[]const f64 = null, // the lane core's round costs by rows (TF_DS_ROUND_MS; null: the served ROUND_MS)
    draft_ms: f64 = draft.draft_ms, // a drafter pass's cost, measured with round_ms on the same backend (TF_DS_DRAFT_MS)
    vision_bias: ?[]const u8 = null, // gate_bias_vl.safetensors (null: the kit's vision/): the image-span routing bias
    modalities: Modalities = default_modalities, // .text: the image routing bias is never loaded (native.zig: the tower)
    image_rows: usize = image_rows_default, // HIP: a request's image rows at most, img_buf's size (TF_DS_IMAGE_TOKENS)
    open_coll: ?coll.Open = null, // the collectives' transport (HIP: w-link's TCP; null on CUDA: NCCL over the links)
    hip_kit: ?[]const u8 = null, // HIP: the AMD kit (manifest.json); null: kit_dir/hip
    disk: bool = false, // sf-disk on (disk.zig): the handshake's plan says " disk=1", so both ranks must agree
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    host: std.heap.ArenaAllocator, // allocations that live as long as the model
    io: std.Io,
    ctx: *const gpu.Context,
    stream: gpu.Stream,
    cfg: Config,
    rank: u32,
    world: u32,
    streams: usize, // the pool's streams (Options.streams)
    round_ms: []const f64, // the lane core's round costs by rows (Options.round_ms, else draft.round_ms)
    draft_ms: f64, // a drafter pass's cost (Options.draft_ms): with round_ms, the profile lanes and chooseK use
    pool_cap: usize,
    context_cap: usize, // the most positions one stream reaches (Options.context; at most pool_cap)
    cache_dir: std.Io.Dir,
    cache_file: std.Io.File,
    ix: rank_cache.Index,
    w: weights.Weights,
    fan: fan_mod.Fan,
    nccl: Nccl, // CUDA: the communicator behind `coll`
    coll: coll.Coll, // the TP collectives the engine calls
    coll_timer: coll.Timer, // TF_DS_COLL_TIME on rank 0: coll.timer points here (off: coll.timer null, this unused)
    staging: gpu.Staging, // host bytes to the device (prompt.upload)
    kit: HipKit, // HIP: the AMD kit every kernel comes from
    aux_which: tri_aux.Which = tri_aux.Which.triton, // HIP: TF_DS_AUX, which Triton launches take w-tri's HIP kernels
    aux: tri_aux.Aux = .{}, // their kernels (Engine.t.aux)
    dk: ?dense.Kernels = null, // HIP: dense.hip's kernels, when the kit has them (Engine.dk)
    fk: ?fitq_experts.Kernels = null, // HIP: fitq_moe.hip's kernels, when the kit has them (Engine.fk)
    fql: ?fitq_linear.Kernels = null, // HIP: fitq_linear.hip's kernels, when the kit has them (Engine.fql)
    rdma_mod: ?gpu.Module = null, // the RDMA kernels (TP2's ring or world 4's rings)
    ring: ?*prompt.Ring = null,
    set: gpu.aot.Set,
    ops: ops_mod.Ops,
    ex: exact.Exact,
    rope_buf: gpu.DeviceBuffer,
    arena: prompt.Arena,
    eng: prompt.Engine,
    ch: prompt.Chunk,
    // TF_DS_PREFILL_SPLIT: a chunk's second half (fillSplit; ch then holds the first), and the fewest rows of a first
    // half worth splitting for (0: off)
    ch2: ?prompt.Chunk = null,
    h_alt_shared: u64 = 0, // single spare h_alt rotated across ch & ch2 in split-prefill (-160 MiB @ 8K, 0-bit exact)
    split_min: usize = 0,
    prefill_chunk: usize = chunk_rows, // TF_DS_PREFILL_CHUNK (2048 default; 4096 with split_min > 0 -> 2x2048 halves)
    // TF_DS_ENGRAM_ROWS=0: fillSplit's Engram phase 0 moves the fp32 projections of the peer's columns, as before the
    // rows exchange (prompt.engramPeerLoad; the same bits either way)
    engram_rows: bool = true,
    engram_shard: engram.Shard = .contiguous, // TF_DS_ENGRAM_SHARD=contiguous|interleaved (OPT-6)
    decode_direct: bool = true, // TF_DS_DECODE_DIRECT=0|1 (default 1: reuse direct_bufs[0..3] for decode/draft RDMA gathers, 0-bit exact)
    split_zip: bool = true, // TF_DS_PREFILL_SPLIT_ZIP=0: the halves one after the other (fillWhole), to compare with
    // TF_DS_WINDOW_LOGITS=DIR (every rank alike): the replay window's teacher-forced logits of each prompt, written by
    // rank 0 (dumpWindow); the head's columns and their gather for 16 rows, and the prompts dumped so far
    window_dir: ?[]const u8 = null,
    window_l: ?gpu.DeviceBuffer = null,
    window_g: ?gpu.DeviceBuffer = null,
    window_k: usize = 0,
    hin: ?*hin_tap.Tap = null,
    caches: prompt.Caches,
    blas: blas.Blas,
    rings: []u64, // each layer's window rings, max_streams slots
    ring_view: []u64, // a filling stream's slot of them
    rd: round.Round,
    graphs: ?round.Graphs = null,
    pgraphs: ?draft.PassGraphs = null, // the drafter pass as CUDA graphs (with graphs)
    dpool: ?draft.Pool = null,
    dr: ?draft.Drafter = null,
    tables: ?engram_io.Tables = null,
    epool: ?*engram_io.Pool = null,
    aio: ?*engram_aio.Aio = null,
    paio: ?*engram_aio.Aio = null, // the prompt chunks' Engram reads, on a ring of their own
    engram_cache: ?*engram_cache.EngramCache = null,
    eh: ?prompt.EngramHost = null,
    host_pos: []i64,
    ids64: []i64,
    vocab: usize,
    logits: []f32, // round.max_rows rows of logits on the host
    head_meta_host: []u32, // world * round.max_rows * 128 u32s (16 KiB): gathered local argmax / Top-64
    amax: u64, // u32 [round.max_rows]: a round's greedy tokens on the device (roundArgmax)
    amax_host: [round.max_rows]u32 = undefined,
    // the stream a fill is running: its slot and its view of the caches (its extent from base)
    fill_slot: usize = 0,
    // Optional mid-split prompt-cache snapshot buffer (~9 MiB): when fillSplit crosses replay on the final chunk and
    // half A ends at a chunk_rows boundary (e.g. 6144 in [4096..8192)), captures the exact rings + raw_kv/raw_score
    // state right after half A so prompt caching saves at last_end without forcing a 2x2048 split.
    snap_mid_buf: u64 = 0,
    snap_mid_slot: usize = 0,
    snap_mid_at: usize = 0,
    // the prompt a fill's chunks come from (the caller's, set for the fill) and the thread reading the next chunk's
    // Engram rows during this one (fillChunk), joined before the prompt can change (joinAhead)
    fill_seq: []const i32 = &.{},
    ahead: ?std.Thread = null,
    // the chunk before this one planned this chunk's Engram rows read-ahead (set where it plans it, whether or not its
    // thread started; cleared by joinAhead and by the chunk taking it): the same on every rank, so fillSplit decides
    // the order of its collectives on it, never on the thread's progress
    ahead_planned: bool = false,
    view: prompt.Caches = undefined,
    // the filling prompt's image spans and their rows (setImages; cleared by fillBegin)
    spans: std.ArrayList(prompt.Span) = .empty,
    img_buf: ?gpu.DeviceBuffer = null,
    image_rows: usize = image_rows_default, // Options.image_rows (imageRowsCap)
    // profiling (lanes' --profile): the last round's forward and absorb, synchronized apart (ns)
    prof: bool = false,
    timer: ?*round.PhaseTimer = null, // a profile's GPU time by phase (eager rounds)
    ptimer: ?*round.PhaseTimer = null, // the same for prompt chunks (fills), a chunk a 'round'
    phase_timer: bool = false, // Options.phase_timer: the handshake said this rank may time its phases
    t_enqueue: u64 = 0, // the host's time to issue the forward (the GPU idle before it)
    // Model.useClock: the rounds' GPU clock gaps summed (ns; gap i = clock i + 1 - clock i: the forward's start to
    // the first stretch, then each stretch, then the wait before the next), and the rounds counted
    clk_ph: [256]u64 = @splat(0), // by the phase of the clock that ends it
    clk_cnt: [256]u64 = @splat(0),
    clk_rounds: u64 = 0,
    t_forward: u64 = 0,
    t_absorb: u64 = 0,
    // sf-disk's identity (disk.zig): the handshake's plan text and the inputs beyond the bundle
    plan_text: []const u8 = "",
    kit_dir: []const u8 = "",
    engram_dir: ?[]const u8 = null,
    token_map: ?[]const u8 = null,
    override_id: []const u8 = "",
    override_path: ?[]const u8 = null,

    /// Loads rank o.rank's weights from the lane's rank cache, links the ranks (rank 0 listens on o.port), opens the
    /// collectives and sets up every buffer. Needs `ctx` current on this thread.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, o: Options) !*Model {
        if (o.world != 2) return error.BadWorld; // FITQ TP2/EP2 only
        if (o.rdma_devices != null and !gpu.features.verbs_rdma) return error.NoVerbsRdma;
        if (o.prefetch and gpu.backend != .hip and !gpu.features.l2_prefetch) return error.NoL2Prefetch;
        if (o.modalities == .text_image and !gpu.features.vision) return error.VisionUnsupported;
        if (o.image_rows < image_rows_min or o.image_rows > image_rows_max) return error.BadImageTokens;
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = undefined;
        m.gpa = gpa;
        m.aux_which = tri_aux.Which.triton;
        m.aux = .{};
        m.dk = null;
        m.fk = null;
        m.fql = null;
        m.override_id = "";
        m.override_path = null;
        if (std.c.getenv("TF_DS_REPLAY_FLOOR")) |v| prompt.replay_floor = std.mem.eql(u8, std.mem.span(v), "1"); // every rank alike
        m.spans = .empty;
        m.img_buf = null;
        m.host = std.heap.ArenaAllocator.init(gpa);
        errdefer m.host.deinit();
        const a = m.host.allocator();
        m.io = io;
        m.ctx = ctx;
        m.rank = o.rank;
        m.world = o.world;
        m.plan_text = "";
        m.kit_dir = try a.dupe(u8, o.kit_dir);
        m.engram_dir = if (o.engram_dir) |e| try a.dupe(u8, e) else null;
        m.token_map = if (o.token_map) |t| try a.dupe(u8, t) else null;
        if (o.streams == 0 or o.streams > max_streams) return error.BadStreams;
        m.streams = o.streams;
        const profile: draft.scheduler_costs.Profile = .{ .round_ms = o.round_ms orelse &draft.round_ms, .draft_ms = o.draft_ms };
        try profile.validate();
        m.round_ms = try a.dupe(f64, profile.round_ms);
        m.draft_ms = profile.draft_ms;
        m.pool_cap = o.pool;
        m.context_cap = try contextCap(o.pool, o.context);
        m.fill_slot = 0;
        m.prof = false;
        m.timer = null;
        m.ptimer = null;
        m.t_enqueue = 0;
        m.t_forward = 0;
        m.t_absorb = 0;
        m.clk_ph = @splat(0);
        m.clk_cnt = @splat(0);
        m.clk_rounds = 0;
        m.dpool = null;
        m.dr = null;
        m.tables = null;
        m.epool = null;
        m.aio = null;
        m.paio = null;
        m.engram_cache = null;
        m.eh = null;
        m.rdma_mod = null;
        m.ring = null;
        m.graphs = null;
        m.pgraphs = null;
        m.ch2 = null;
        // every rank alike (the plan text carries it)
        m.split_min = if (std.c.getenv("TF_DS_PREFILL_SPLIT")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting else 0;
        m.prefill_chunk = if (std.c.getenv("TF_DS_PREFILL_CHUNK")) |v| blk: {
            const s = std.mem.span(v);
            if (s.len == 0) break :blk chunk_rows;
            const val = std.fmt.parseInt(usize, s, 10) catch return error.BadSetting;
            if (val != chunk_rows and val != 2 * chunk_rows and val != 4 * chunk_rows) return error.BadSetting;
            break :blk val;
        } else chunk_rows;
        if (m.prefill_chunk > chunk_rows and m.split_min == 0) return error.BadSetting;
        m.decode_direct = if (std.c.getenv("TF_DS_DECODE_DIRECT")) |v| blk: {
            const s = std.mem.span(v);
            if (s.len == 0 or std.mem.eql(u8, s, "1")) break :blk true;
            if (std.mem.eql(u8, s, "0")) break :blk false;
            return error.BadSetting;
        } else true;
        fitq_experts.prefill_down_bf16 = if (std.c.getenv("TF_DS_MOE_PREFILL_BF16")) |v| blk: {
            const s = std.mem.span(v);
            if (s.len == 0 or std.mem.eql(u8, s, "0")) break :blk false;
            if (std.mem.eql(u8, s, "1")) break :blk true;
            return error.BadSetting;
        } else false;
        const fq2_row_env: ?u8 = if (std.c.getenv("TF_DS_FQ2_PREFILL_ROW")) |v| blk: {
            const s = std.mem.span(v);
            if (s.len == 0) break :blk null;
            const val = std.fmt.parseInt(u8, s, 10) catch return error.BadSetting;
            if (val > 3) return error.BadSetting;
            break :blk val;
        } else null;
        fitq_linear.fq2_prefill_row_mode = fq2_row_env orelse 2;
        prompt.index_approx_mode = if (std.c.getenv("TF_DS_INDEX_APPROX")) |v| blk: {
            const s = std.mem.span(v);
            if (s.len == 0 or std.mem.eql(u8, s, "0")) break :blk 0;
            const val = std.fmt.parseInt(u8, s, 10) catch return error.BadSetting;
            if (val > 5) return error.BadSetting;
            break :blk val;
        } else 0;
        m.split_zip = if (std.c.getenv("TF_DS_PREFILL_SPLIT_ZIP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        m.engram_rows = if (std.c.getenv("TF_DS_ENGRAM_ROWS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        m.engram_shard = try engram.shardSetting(if (std.c.getenv(engram.shard_env)) |v| std.mem.span(v) else null);
        // TF_DS_HC_INLINE, before identity builds the plan text that carries it: the value the rounds run with
        _ = try resolveHcInline();
        m.phase_timer = o.phase_timer;
        m.image_rows = if (o.modalities == .text_image) o.image_rows else 0;
        m.window_dir = if (std.c.getenv("TF_DS_WINDOW_LOGITS")) |v| std.mem.span(v) else null;
        m.window_l = null;
        m.window_g = null;
        m.window_k = 0;
        m.hin = null;
        const d = ctx.d;
        m.cfg = try Config.read(a, io, o.model_dir);
        const c = &m.cfg;
        if (std.c.getenv("TF_DS_CAPTURE_HIN_DIR")) |v| if (std.mem.trim(u8, std.mem.span(v), " \t\r\n").len > 0) {
            m.split_min = 0;
            m.prefill_chunk = chunk_rows;
            m.engram_rows = false;
            m.engram_shard = .contiguous;
        };
        m.stream = try gpu.Stream.init(d, true);
        errdefer m.stream.deinit();
        // 32 MiB: a split prompt half's Engram rows (n x the projection's K bf16, 6 MiB at 1,024 rows) go up in one
        // piece behind the queued GPU work; a 4 MiB ring cut them into 2 MiB pieces whose third waited for the first to be
        // copied, i.e. for the whole queued step, with the host blocked and the GPU then idle (rank 1 trace on 7aa9b40:
        // 1-8 ms before the second half's early Engram projection)
        const staging_bytes: usize = if (m.prefill_chunk >= 4 * chunk_rows) (64 << 20) else (32 << 20);
        m.staging = try gpu.Staging.init(d, staging_bytes);
        errdefer m.staging.deinit();
        // HIP: the AMD kit first (ADAPTER.md 7.4: every code object checked against its manifest, every kernel this
        // configuration reaches resolved), so a refused kit fails before the weights load, and its manifest's hash is
        // there for the peers' handshake
        if (gpu.backend == .hip) {
            const caps = try ctx.caps();
            m.kit = try gpu.Kit.open(gpa, io, d, o.hip_kit orelse try std.fs.path.join(a, &.{ o.kit_dir, "hip" }), caps.archName(), .{ .drafts = o.drafts, .engram = c.engram_layers.slice().len > 0, .graphs = o.graphs, .vision = o.modalities == .text_image and o.rank == 0 });
            m.aux_which = try tri_aux.Which.fromEnv();
        }
        errdefer if (gpu.backend == .hip) m.kit.deinit();

        // the weights (and the DSpark blocks) from the lane's rank cache
        m.cache_dir = try std.Io.Dir.cwd().openDir(io, o.cache_dir, .{ .iterate = true });
        errdefer m.cache_dir.close(io);
        const cache_name = try rank_cache.find(a, io, m.cache_dir, o.rank, o.world);
        m.ix = try rank_cache.open(gpa, io, m.cache_dir, cache_name);
        errdefer m.ix.deinit();
        m.cache_file = try m.cache_dir.openFile(io, cache_name, .{});
        errdefer m.cache_file.close(io);
        const sp = try fan_mod.split(o.rank, o.world);
        // TF_DS_WEIGHT_OVERRIDE: sidecar TFDSRK01 file overriding individual tensors or sparse expert slices in-place on GPU
        var ov_file: ?std.Io.File = null;
        defer if (ov_file) |*f| f.close(io);
        var ov_ix: ?rank_cache.Index = null;
        defer if (ov_ix) |*ix| ix.deinit();
        if (std.c.getenv("TF_DS_WEIGHT_OVERRIDE")) |v| if (std.mem.span(v).len > 0) {
            const ov_path = std.mem.span(v);
            ov_file = try std.Io.Dir.cwd().openFile(io, ov_path, .{});
            ov_ix = try rank_cache.openFile(gpa, io, ov_file.?);
            m.override_path = try a.dupe(u8, ov_path);
            m.override_id = try normalizeOverrideId(a, ov_path, o.rank);
            std.log.info("dsv41: rank {d} opened weight override {s} ({d} entries, id {s})", .{ o.rank, ov_path, ov_ix.?.entries.count(), m.override_id });
        };
        const ov_cache: ?weights.OverrideCache = if (ov_file != null and ov_ix != null)
            .{ .file = ov_file.?, .index = &ov_ix.?, .io = io }
        else
            null;
        m.w = try weights.load(gpa, d, .{ .cache = .{ .file = m.cache_file, .index = &m.ix, .io = io, .override = ov_cache } }, c.*, sp, o.drafts);
        errdefer m.w.deinit();
        if (o.drafts and m.w.dspark == null) return error.NoDrafter;
        if (gpu.backend == .hip) {
            const w_gib = @as(f64, @floatFromInt(m.w.bytes)) / @as(f64, 1 << 30);
            if (hostMemInfo(io)) |hm| {
                const nc_gib = @as(f64, @floatFromInt(hm.nonCma())) / @as(f64, 1 << 30);
                const a_gib = @as(f64, @floatFromInt(hm.available)) / @as(f64, 1 << 30);
                const c_gib = @as(f64, @floatFromInt(hm.cma_free)) / @as(f64, 1 << 30);
                std.log.info("dsv41: rank {d} weights loaded ({d:.2} GiB), NonCmaAvail {d:.2} GiB (MemAvailable {d:.2} GiB, CmaFree {d:.2} GiB)", .{ o.rank, w_gib, nc_gib, a_gib, c_gib });
                if (hm.nonCma() < 6 * (@as(u64, 1) << 30)) {
                    std.log.err("dsv41: rank {d} aborting before arena alloc to prevent kernel OOM: NonCmaAvail {d:.2} GiB < 6.0 GiB floor (MemAvailable {d:.2} GiB, CmaFree {d:.2} GiB, weights {d:.2} GiB)", .{ o.rank, nc_gib, a_gib, c_gib, w_gib });
                    return error.OutOfDeviceMemory;
                }
            } else {
                std.log.info("dsv41: rank {d} weights loaded ({d:.2} GiB)", .{ o.rank, w_gib });
            }
        }

        // the ranks' links (rank 0 listens: rank 1 retries its connect while rank 0 loads), then the collectives: a
        // transport handed in (HIP: w-link's host-staged TCP, after the peers' handshake on coll.Identity), else NCCL
        // over the links
        m.fan = try fan_mod.Fan.open(io, o.master, o.port, o.rank, o.world);
        errdefer m.fan.close();
        if (o.open_coll) |open_coll| {
            var plan: [512]u8 = undefined;
            const id = try m.identity(o, &plan);
            m.plan_text = try a.dupe(u8, id.plan);
            m.coll = try open_coll(gpa, io, ctx, if (gpu.backend == .hip) m.kit else null, &m.fan, &id);
        } else if (gpu.backend == .cuda) {
            m.nccl = try comm_mod.Comm.fromFan(&m.fan, o.rank, o.world);
            m.coll = m.nccl.coll();
        } else return error.NoCollective;
        errdefer m.coll.close();
        if (o.graphs and !m.coll.capturable) return error.GraphsNeedCapturableCollective;
        // TF_DS_COLL_TIME (coll.Timer): every rank checks the value, rank 0 times its calls (lanes logs them)
        if (try coll.Timer.parseMode(if (std.c.getenv("TF_DS_COLL_TIME")) |v| std.mem.span(v) else null)) |mode| {
            if (o.graphs) return error.CollTimeNeedsEagerRounds; // a replayed graph makes no host call to time
            if (o.rank == 0) {
                m.coll_timer = .{ .mode = mode };
                m.coll.timer = &m.coll_timer;
            }
        }
        // TP2: the decode gathers' RDMA ring (both ranks connect before either returns)
        if (gpu.features.verbs_rdma and o.rdma_devices != null) {
            const list = o.rdma_devices.?;
            if (!gpu.kernels.available) return error.NoKernelImages;
            m.rdma_mod = try gpu.Module.load(d, gpu.kernels.dsv41_rdma);
            var devices: std.ArrayList([]const u8) = .empty;
            var it = std.mem.splitScalar(u8, list, ',');
            while (it.next()) |dev| try devices.append(a, dev);
            m.ring = try openRing(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, &m.coll, m.stream);
        }
        errdefer if (gpu.features.verbs_rdma) if (m.ring) |r| r.destroy(gpa);
        errdefer if (m.rdma_mod) |*x| x.unload();

        if (gpu.backend == .cuda) {
            // kernels: the recorded Triton set and the torch-op images
            m.set = try gpu.aot.Set.load(gpa, io, d, ctx.device, o.aot_dir orelse try std.fs.path.join(a, &.{ o.kit_dir, "aot" }));
            errdefer m.set.deinit();
            if (!gpu.kernels.available) return error.NoKernelImages;
            m.ops = try ops_mod.Ops.load(d, gpu.kernels.torch_pointwise, gpu.kernels.torch_movement, gpu.kernels.dsv41_ops);
            errdefer m.ops.unload();
            m.ex = try exact.Exact.load(d, gpu.kernels.dsv41_torch);
        } else {
            // from the kit opened above: the Triton variants and the helpers, never resolved mid-request
            const caps = try ctx.caps();
            m.set = try gpu.aot.Set.fromKit(gpa, m.kit);
            errdefer m.set.deinit();
            m.ops = try hip_load.ops(m.kit, caps.wall_clock_hz);
            m.ex = try hip_load.exact(m.kit);
            m.aux = try hip_load.aux(m.kit, m.aux_which);
            var nb: [32]u8 = undefined;
            std.log.info("dsv41: w-tri's HIP kernels in place of Triton: {s} (TF_DS_AUX)", .{m.aux_which.name(&nb)});
            m.dk = try hip_load.dense(m.kit);
            m.fk = try hip_load.fitqExperts(m.kit);
            m.fql = try hip_load.fitqLinear(m.kit);
        }
        errdefer m.unloadKernels();
        // the paced L2 prefetch needs its kernel: CUDA's tf_ds_l2_prefetch_kernel, on HIP the kit's glue.l2_prefetch
        // (a touch into the 32 MB memory-side cache); a kit without it refuses TF_DS_L2_PREFETCH here
        if (o.prefetch and m.ops.l2_prefetch == null) return error.NoL2Prefetch;
        // a checkpoint with dense projections or FITQ experts needs dense.hip / fitq_moe.hip kernels
        var is_pure_fitq2 = false;
        for (m.w.layers) |lay| {
            const any_dense = lay.wq_a.dense != 0 or lay.wq_b.dense != 0 or lay.wkv.dense != 0 or lay.wo_a[0].dense != 0 or lay.wo_b.dense != 0 or (lay.shared != null and (lay.shared.?.w1.dense != 0 or lay.shared.?.w2.dense != 0));
            const any_bf16_dense = (lay.wq_a.dense != 0 and lay.wq_a.fp8_scales == 0) or
                (lay.wq_b.dense != 0 and lay.wq_b.fp8_scales == 0) or
                (lay.wkv.dense != 0 and lay.wkv.fp8_scales == 0) or
                (lay.wo_a[0].dense != 0 and lay.wo_a[0].fp8_scales == 0);
            const any_fp8 = lay.wq_a.fp8_scales != 0 or lay.wq_b.fp8_scales != 0 or lay.wkv.fp8_scales != 0 or lay.wo_a[0].fp8_scales != 0 or lay.wo_b.fp8_scales != 0 or (lay.idx_wq_b != null and lay.idx_wq_b.?.fp8_scales != 0) or (lay.engram_wkv != null and lay.engram_wkv.?.fp8_scales != 0) or (lay.shared != null and (lay.shared.?.w1.fp8_scales != 0 or lay.shared.?.w2.fp8_scales != 0));
            if (any_dense and m.dk == null) {
                std.log.err("layer {d} has a dense projection and the kit has no dense.gemv / dense.swiglu", .{lay.idx});
                return error.MissingKernel;
            }
            if (any_bf16_dense and m.dk.?.gemv_bf16 == null) {
                std.log.err("layer {d} has a bf16-output dense projection and the kit has no dense.gemv_bf16", .{lay.idx});
                return error.MissingKernel;
            }
            if (any_fp8 and (m.dk == null or m.dk.?.fp8_gemv_wmma_ks4 == null or m.dk.?.fp8_gemv_wmma_ks8 == null or m.dk.?.fp8_gemv_bf16_wmma_ks8 == null or m.dk.?.fp8_gemm_wmma_128_f32 == null or m.dk.?.fp8_gemm_wmma_128_bf16 == null or m.dk.?.fp8_gemm_wmma_64_f32 == null or m.dk.?.fp8_gemm_wmma_64_bf16 == null)) {
                std.log.err("layer {d} has an FP8 projection and the kit is missing fp8.* kernels", .{lay.idx});
                return error.MissingKernel;
            }
            if (lay.fitq_experts) |fex| {
                if (m.fk == null) {
                    std.log.err("layer {d} has FITQ routed experts and the kit has no fitq.moe.* kernels", .{lay.idx});
                    return error.MissingKernel;
                }
                if (fex.desc != 0) {
                    is_pure_fitq2 = true;
                    const fk = m.fk.?;
                    if (fk.fq2_rot_in == null or fk.fq2_rot_mid == null or fk.fq2_dec_route == null or fk.fq2_pre_route == null or
                        fk.fq2_gateup_dec == null or fk.fq2_down_dec == null or fk.fq2_gateup_pre == null or fk.fq2_down_pre == null or fk.fq2_combine == null)
                    {
                        std.log.err("layer {d} has FITQ 2.0 routed experts and the kit is missing fitq2.moe.* kernels", .{lay.idx});
                        return error.MissingKernel;
                    }
                }
            }
            const any_fitq_lin = lay.wq_a.fitq != null or lay.wq_b.fitq != null or lay.wkv.fitq != null or lay.wo_a[0].fitq != null or lay.wo_b.fitq != null or (lay.shared != null and (lay.shared.?.w1.fitq != null or lay.shared.?.w2.fitq != null)) or (lay.engram_wkv != null and lay.engram_wkv.?.fitq != null);
            if (any_fitq_lin and m.fql == null) {
                std.log.err("layer {d} has a FITQ linear projection and the kit has no fitq.lin.* kernels", .{lay.idx});
                return error.MissingKernel;
            }
            if (lay.q4_experts != null) {
                const ok = m.dk != null and m.dk.?.fp8_moe_q4_gateup != null and m.dk.?.fp8_moe_q4_down != null and m.fk != null;
                if (!ok) {
                    std.log.err("layer {d} has Q4 routed experts and the kit is missing fp8.moe_q4_* / fitq.moe.* kernels", .{lay.idx});
                    return error.MissingKernel;
                }
            }
        }
        if (m.w.dspark) |ds| {
            if (ds.main_proj.fp8_scales != 0 and (m.dk == null or m.dk.?.fp8_gemv_bf16_wmma_ks8 == null or m.dk.?.fp8_gemm_wmma_64_bf16 == null or m.dk.?.fp8_gemm_wmma_128_bf16 == null)) {
                std.log.err("dspark main_proj is FP8 and the kit is missing fp8.* kernels", .{});
                return error.MissingKernel;
            }
            for (ds.blocks) |lay| {
                const any_fp8 = lay.wq_a.fp8_scales != 0 or lay.wq_b.fp8_scales != 0 or lay.wkv.fp8_scales != 0 or lay.wo_a[0].fp8_scales != 0 or lay.wo_b.fp8_scales != 0 or (lay.shared != null and (lay.shared.?.w1.fp8_scales != 0 or lay.shared.?.w2.fp8_scales != 0));
                if (any_fp8 and (m.dk == null or m.dk.?.fp8_gemv_wmma_ks4 == null or m.dk.?.fp8_gemv_wmma_ks8 == null or m.dk.?.fp8_gemv_bf16_wmma_ks8 == null or m.dk.?.fp8_shared_swiglu_wmma_ks8 == null or m.dk.?.fp8_gemm_wmma_64_f32 == null or m.dk.?.fp8_gemm_wmma_64_bf16 == null or m.dk.?.fp8_gemm_wmma_128_f32 == null or m.dk.?.fp8_gemm_wmma_128_bf16 == null)) {
                    std.log.err("dspark layer {d} has an FP8 projection and the kit is missing fp8.* kernels", .{lay.idx});
                    return error.MissingKernel;
                }
                if (lay.q4_experts != null) {
                    const ok = m.dk != null and m.dk.?.fp8_moe_q4_gateup != null and m.dk.?.fp8_moe_q4_down != null and m.fk != null;
                    if (!ok) {
                        std.log.err("dspark layer {d} has Q4 routed experts and the kit is missing fp8.moe_q4_* / fitq.moe.* kernels", .{lay.idx});
                        return error.MissingKernel;
                    }
                }
            }
        }
        if (fq2_row_env == null and is_pure_fitq2) {
            // Pure FITQ 2.0 (3.25bpw): exact Block-128 prefill (mode=0) preserves 0-bit KLD parity & wo_a->wo_b fusion.
            fitq_linear.fq2_prefill_row_mode = 0;
        }
        if (m.w.head.dense != 0 and m.dk == null) {
            std.log.err("head is dense and the kit has no dense.gemv", .{});
            return error.MissingKernel;
        }
        if (m.w.head.fitq != null and m.fql == null) {
            std.log.err("head is FITQ and the kit has no fitq.lin.* kernels", .{});
            return error.MissingKernel;
        }

        // the RoPE tables (the served build's bits: torch CPU pow and polar) for every position a stream reaches
        const half = c.rope_dim / 2;
        const rope_rows = m.context_cap + round.max_rows + 1;
        m.rope_buf = try gpu.DeviceBuffer.alloc(d, 4 * rope_rows * half * 4);
        errdefer m.rope_buf.free();
        {
            const part = try gpa.alloc(u8, rope_rows * half * 4);
            defer gpa.free(part);
            for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, j| {
                var f = try std.Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ o.kit_dir, name }), .{});
                defer f.close(io);
                // a table of fewer rows than the context
                if (try f.readPositionalAll(io, part, 0) != part.len) return error.ShortRopeTable;
                try m.rope_buf.upload(j * part.len, part);
            }
        }
        const tbl = rope_rows * half * 4;
        const rope: prompt.Rope = .{ .cos = m.rope_buf.ptr, .sin = m.rope_buf.ptr + tbl };
        const rope_c: prompt.Rope = .{ .cos = m.rope_buf.ptr + 2 * tbl, .sin = m.rope_buf.ptr + 3 * tbl };

        m.arena = try prompt.Arena.init(d, o.arena_bytes);
        errdefer m.arena.deinit();
        m.eng = .{ .d = d, .s = m.stream, .t = .{ .set = &m.set, .stream = m.stream, .aux = if (gpu.backend == .hip) &m.aux else null }, .blas = undefined, .comm = &m.coll, .ops = &m.ops, .exact = &m.ex, .c = c, .w = &m.w, .world = sp.world, .plain = rope, .compressed = rope_c, .ring = m.ring, .staging = &m.staging, .dk = if (m.dk) |*k| k else null, .fk = if (m.fk) |*k| k else null, .fql = if (m.fql) |*k| k else null };
        m.eng.round_rows = o.round_rows;
        // split prefill: two halves in the space of one whole chunk (TP2 only; an Engram layer past the replay cut would
        // need fillSplit's Engram steps after it)
        if (m.split_min > 0) {
            for (c.engram_layers.slice()) |l| if (l >= c.layers / 2) return error.SplitEngramPastCut;
        }
        const caps = chunkCapsFor(m.split_min, m.prefill_chunk); // (the handshake's chunk_caps)
        // a chunk's compressed keys are its stream's (to the context); the caches hold every stream's extent (the pool)
        // When split prefill is active, hs[0] and hs[1] run sequentially on one stream so they share ONE ephemeral
        // scratch pool (FITQ/linear/BLAS/attention/indexer/MoE/Engram kv/taps).
        const ga_bytes_0 = sp.world * caps[0] * c.hidden * 4;
        const ga_bytes_1 = sp.world * caps[1] * c.hidden * 4;
        const use_direct = m.coll.direct_bufs[0] != 0 and m.coll.direct_bufs[1] != 0 and
            m.coll.direct_buf_bytes >= ga_bytes_0 and
            (caps[1] == 0 or (m.coll.direct_bufs[2] != 0 and m.coll.direct_bufs[3] != 0 and m.coll.direct_buf_bytes >= ga_bytes_1));
        var ew_k: usize = 0;
        var ew_n: usize = 0;
        for (m.w.layers) |lay| if (lay.engram_wkv) |ew| {
            ew_k = @max(ew_k, ew.k);
            ew_n = @max(ew_n, ew.n);
        };
        const p0_0 = std.mem.alignForward(usize, sp.world * caps[0] * ew_k * 2, 4096);
        const p1_0 = std.mem.alignForward(usize, sp.world * caps[0] * (ew_n / 2) * 2, 4096);
        const p0_1 = std.mem.alignForward(usize, sp.world * caps[1] * ew_k * 2, 4096);
        const p1_1 = std.mem.alignForward(usize, sp.world * caps[1] * (ew_n / 2) * 2, 4096);
        const engram_direct_need = p0_0 + p1_0 + (if (caps[1] > 0) p0_1 + p1_1 else 0);
        const use_direct_engram = use_direct and m.engram_rows and ew_n > 0 and prompt.engramHalves(&m.eng) and
            m.coll.direct_engram_base != 0 and m.coll.direct_engram_bytes >= engram_direct_need;
        var all_engram_fused_add = use_direct_engram;
        if (all_engram_fused_add) {
            const has_fp8_add = m.dk != null and
                m.dk.?.fp8_gemm_wmma_128_add_bf16 != null and m.dk.?.fp8_gemm_wmma_64_add_bf16 != null;
            const has_fq2_add = m.fql != null and
                m.fql.?.fq2_rot_q_b128 != null and m.fql.?.fq2_pre128_plain8_add_bf16 != null;
            for (m.w.layers) |lay| if (lay.engram_wkv) |ew| {
                const fp8_ok = has_fp8_add and ew.dense != 0 and ew.fp8_scales != 0 and ew.k % 32 == 0 and ew.dense % 16 == 0 and ew.n % 2 == 0;
                const fq2_ok = has_fq2_add and if (ew.fitq) |fl|
                    (fl.kind == .plain8_b128 and fl.rot_in == 128 and fl.rot_out == 128 and
                        ew.k > 0 and ew.k <= 5120 and ew.k % 128 == 0 and (ew.n / 2) > 0 and (ew.n / 2) % 128 == 0)
                else
                    false;
                if (!fp8_ok and !fq2_ok) {
                    all_engram_fused_add = false;
                    break;
                }
            };
        }
        const engram_other: u64 = if (use_direct_engram and !all_engram_fused_add) try m.arena.take(@max(caps[0], caps[1]) * (ew_n / 2) * 4) else 0;
        const dir0: ?prompt.Chunk.Direct = if (use_direct) .{
            .ga = m.coll.direct_bufs[0],
            .gm = m.coll.direct_bufs[1],
            .ekg_p0 = if (use_direct_engram) m.coll.direct_engram_base else 0,
            .ekg_p1 = if (use_direct_engram) m.coll.direct_engram_base + p0_0 else 0,
            .ekg_other = engram_other,
        } else null;
        const dir1: ?prompt.Chunk.Direct = if (use_direct and caps[1] > 0) .{
            .ga = m.coll.direct_bufs[2],
            .gm = m.coll.direct_bufs[3],
            .ekg_p0 = if (use_direct_engram) m.coll.direct_engram_base + p0_0 + p1_0 else 0,
            .ekg_p1 = if (use_direct_engram) m.coll.direct_engram_base + p0_0 + p1_0 + p0_1 else 0,
            .ekg_other = engram_other,
        } else null;
        if (caps[1] > 0) {
            const shared = try prompt.allocSharedScratch(&m.eng, &m.arena, @max(caps[0], caps[1]), m.context_cap);
            m.h_alt_shared = shared.h_alt;
            m.ch = try prompt.Chunk.initWithDirect(&m.eng, &m.arena, caps[0], m.context_cap, shared, dir0);
            m.ch2 = try prompt.Chunk.initWithDirect(&m.eng, &m.arena, caps[1], m.context_cap, shared, dir1);
            m.ch.h_alt_shared = &m.h_alt_shared;
            m.ch2.?.h_alt_shared = &m.h_alt_shared;
        } else {
            m.ch = try prompt.Chunk.initWithDirect(&m.eng, &m.arena, caps[0], m.context_cap, null, dir0);
        }
        if (use_direct) {
            if (use_direct_engram) {
                std.log.info("dsv41: rank {d} direct zero-copy RDMA gather enabled ({d} bufs x {d} MiB + {d} MiB engram direct)", .{ o.rank, if (caps[1] > 0) @as(usize, 4) else @as(usize, 2), m.coll.direct_buf_bytes >> 20, engram_direct_need >> 20 });
            } else {
                std.log.info("dsv41: rank {d} direct zero-copy RDMA gather enabled ({d} bufs x {d} MiB)", .{ o.rank, if (caps[1] > 0) @as(usize, 4) else @as(usize, 2), m.coll.direct_buf_bytes >> 20 });
            }
        } else if (m.coll.direct_bufs[0] != 0 and m.coll.direct_buf_bytes < ga_bytes_0) {
            std.log.warn("dsv41: rank {d} direct RDMA buffer ({d} KiB) too small for chunk cap {d} (need TF_COLL_DIRECT_KIB>={d}); falling back to staged gathers", .{ o.rank, m.coll.direct_buf_bytes >> 10, caps[0], ga_bytes_0 >> 10 });
        }
        m.caches = try prompt.Caches.init(&m.eng, &m.arena, o.pool, m.streams);
        m.blas = try blas.Blas.open(m.stream, m.ch.blas_ws);
        errdefer m.blas.close();
        m.eng.blas = &m.blas;
        m.rings = try a.alloc(u64, c.layers);
        m.ring_view = try a.alloc(u64, c.layers);
        for (m.rings) |*r| {
            r.* = try m.arena.take(m.streams * m.eng.ringBytes());
            try gpu.fill8Async(d, m.stream.handle, r.*, 0, m.streams * m.eng.ringBytes());
        }
        if (caps[1] > 0) {
            m.snap_mid_buf = try m.arena.take(m.snapBytes());
        }
        const rd_en_max: usize = blk: {
            var mx: usize = c.hidden;
            for (m.w.layers) |lay| if (lay.engram_wkv) |ew| {
                mx = @max(mx, ew.n);
            };
            break :blk mx;
        };
        const dr_rows_max: usize = if (c.dspark_block > 0) draft.Drafter.rowCapacity(m.streams, c.dspark_block) else 0;
        const dec_direct_need: usize = @max(
            @max(sp.world * o.round_rows * rd_en_max * 4, sp.world * o.round_rows * 512),
            sp.world * dr_rows_max * c.hidden * 4,
        );
        const can_dec_direct = gpu.backend == .hip and sp.world == 2 and m.decode_direct and
            m.coll.direct_bufs[0] != 0 and m.coll.direct_bufs[1] != 0 and
            m.coll.direct_bufs[2] != 0 and m.coll.direct_bufs[3] != 0 and
            m.coll.direct_buf_bytes >= dec_direct_need;
        const db = m.coll.direct_bufs;
        const rd_direct: round.Round.DirectBufs = if (can_dec_direct)
            .{ .ga = db[0], .gm = db[1], .ekg = db[2], .head_meta = db[3] }
        else
            .{};
        const dr_direct: draft.Drafter.DirectBufs = if (can_dec_direct)
            .{ .ga = db[0], .gm = db[1] }
        else
            .{};
        if (can_dec_direct) {
            std.log.info("dsv41: rank {d} decode/draft direct zero-copy RDMA enabled (reusing direct_bufs[0..3])", .{o.rank});
        }
        if (fitq_experts.prefill_down_bf16) {
            std.log.info("dsv41: rank {d} FITQ MoE prefill BF16 down_out enabled (-125.8 MiB scratch at cap=2048)", .{o.rank});
        }
        if (prompt.index_approx_mode != 0) {
            std.log.info("dsv41: rank {d} 2-stage IU4 coarse-to-fine indexer enabled (mode={d}, n_comp>=32K)", .{ o.rank, prompt.index_approx_mode });
        }
        m.rd = try round.Round.initWithDirect(&m.eng, &m.arena, a, m.context_cap, rd_direct); // buckets to the context
        errdefer m.rd.deinit(&m.eng);
        m.amax = try m.arena.take(round.max_rows * 4);
        if (o.graphs) {
            m.graphs = round.Graphs.init(gpa);
            if (std.c.getenv("TF_DS_GRAPHS_EAGER")) |v| m.graphs.?.eager_every = std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting;
        }
        errdefer if (m.graphs) |*g| g.deinit();
        if (o.side) try m.rd.useSide(&m.eng);
        if (o.prefetch) try m.rd.usePrefetch(&m.eng);
        if (o.drafts) {
            if (gpu.backend == .hip) {
                if (hostMemInfo(io)) |hm| {
                    if (hm.nonCma() < 4 * (@as(u64, 1) << 30)) {
                        const nc_gib = @as(f64, @floatFromInt(hm.nonCma())) / @as(f64, 1 << 30);
                        const a_gib = @as(f64, @floatFromInt(hm.available)) / @as(f64, 1 << 30);
                        const c_gib = @as(f64, @floatFromInt(hm.cma_free)) / @as(f64, 1 << 30);
                        std.log.err("dsv41: rank {d} aborting before DSpark init to prevent kernel OOM: NonCmaAvail {d:.2} GiB < 4.0 GiB floor (MemAvailable {d:.2} GiB, CmaFree {d:.2} GiB)", .{ o.rank, nc_gib, a_gib, c_gib });
                        return error.OutOfDeviceMemory;
                    }
                }
            }
            m.dpool = try draft.Pool.init(&m.eng, &m.arena, m.streams);
            m.dr = try draft.Drafter.initMaxWithDirect(&m.eng, &m.arena, sp, m.streams, dr_direct);
            if (o.graphs) {
                m.pgraphs = draft.PassGraphs.init(gpa);
                m.dr.?.graphs = &m.pgraphs.?;
            }
        }
        errdefer if (m.pgraphs) |*g| g.deinit();
        try m.stream.synchronize();
        try ctx.synchronize(); // the setup's legacy-stream copies too
        if (gpu.backend == .hip) {
            const used_gib = @as(f64, @floatFromInt(m.arena.used)) / @as(f64, 1 << 30);
            const res_gib = @as(f64, @floatFromInt(m.arena.reserved)) / @as(f64, 1 << 30);
            if (hostMemInfo(io)) |hm| {
                const nc_gib = @as(f64, @floatFromInt(hm.nonCma())) / @as(f64, 1 << 30);
                const a_gib = @as(f64, @floatFromInt(hm.available)) / @as(f64, 1 << 30);
                const c_gib = @as(f64, @floatFromInt(hm.cma_free)) / @as(f64, 1 << 30);
                std.log.info("dsv41: rank {d} arena ready (used {d:.2} GiB, reserved {d:.2} GiB, NonCmaAvail {d:.2} GiB, MemAvailable {d:.2} GiB, CmaFree {d:.2} GiB)", .{ o.rank, used_gib, res_gib, nc_gib, a_gib, c_gib });
            }
        }

        // Engram on the host: the compressed token map, the multipliers, the tables and 64 readers
        if (o.engram_dir) |edir| {
            const map_text = try std.Io.Dir.cwd().readFileAlloc(io, o.token_map orelse return error.NoTokenMap, a, .limited(1 << 26));
            const map = try std.json.parseFromSliceLeaky([]i32, a, map_text, .{});
            const EngramJson = struct { multipliers: [][]i64 };
            const ej_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ o.kit_dir, "engram.json" }), a, .limited(1 << 26));
            const ej = try std.json.parseFromSliceLeaky(EngramJson, a, ej_text, .{ .ignore_unknown_fields = true });
            var mult: [engram.max_layers][engram.max_ngram]i64 = @splat(@splat(0));
            for (ej.multipliers, 0..) |row, l| for (row, 0..) |v, k| {
                mult[l][k] = v;
            };
            m.tables = try engram_io.Tables.open(gpa, io, edir);
            if (!o.engram_aio) m.epool = try engram_io.Pool.init(gpa, io, 64);
            m.eh = try prompt.EngramHost.initWithShard(a, c, engram.Hasher.init(c.*, map, mult), &m.tables.?, m.epool, sp.rank, sp.world, m.prefill_chunk, m.engram_shard);
            if (o.engram_aio) {
                // a round's reads, 2 x 12 x its rows at most: 1,024 slots for each 16 rows of the round-row setting
                m.aio = try engram_aio.Aio.init(gpa, io, 1024 * ((o.round_rows + 15) / 16));
                m.eh.?.aio = m.aio;
                // a prompt chunk's reads (2 x 12 x 2,048 at most): a ring of 4,096 slots (32 MiB), 1,024 rows a batch
                m.paio = try engram_aio.Aio.init(gpa, io, 4096);
                m.eh.?.paio = m.paio;
            }
        } else if (c.engram_layers.slice().len > 0) return error.NoEngramTables;
        errdefer if (m.tables) |*t| t.close();
        errdefer if (m.epool) |p| p.deinit(gpa);
        errdefer if (m.aio) |x| x.deinit();
        errdefer if (m.paio) |x| x.deinit();

        // a vision checkpoint's image routing bias (without it a prompt with images is refused; text runs as ever)
        if (gpu.features.vision and c.vision and o.modalities == .text_image) {
            const path = o.vision_bias orelse try std.fs.path.join(a, &.{ o.kit_dir, "vision", "gate_bias_vl.safetensors" });
            // HIP: both ranks need it (a rank without it would refuse the spans its peer routes): none starts without
            m.loadVisionBias(path) catch |err| if (gpu.backend == .hip or o.vision_bias != null or err != error.FileNotFound) return if (err == error.FileNotFound) error.NoVisionKit else err;
            // HIP: a request's image rows at most (Options.image_rows), at open: an image prompt allocates nothing
            if (gpu.backend == .hip) m.img_buf = try gpu.DeviceBuffer.alloc(m.ctx.d, m.image_rows * c.hidden * 2);
        }
        errdefer if (m.img_buf) |*b| b.free();

        // OPT-6: swap middle K-third of engram_wkv in-place across ranks BEFORE engramPeerLoad so both ranks
        // own 4× 2-gram + 4× 3-gram + 4× 4-gram heads with zero checkpoint edits and zero extra VRAM.
        if (m.engram_shard == .interleaved and m.eh != null) try prompt.engramSwapInterleaved(&m.eng);
        // engramHalves' Engram rows exchange: the peer's projection of this rank's columns (both ranks alike;
        // Phase 9C P1: enabled for both fillWhole and fillSplit so 2048-row chunks stay <= 40 MiB RDMA).
        if (m.engram_rows and m.eh != null and prompt.engramHalves(&m.eng)) try prompt.engramPeerLoad(&m.eng, &m.arena);
        if (m.ch.ekg_p0 != 0) {
            for (c.engram_layers.slice(), 0..) |_, j| {
                if (j >= m.eng.engram_peer.len or m.eng.engram_peer[j] == null) return error.EngramShape;
            }
        }
        // Engram host-RAM acceleration (OOM-guarded after arena, vision buf, and peer weights are allocated).
        if (m.eh) |*eh| {
            const apst_keep = if (std.c.getenv("TF_DS_ENGRAM_APST_KEEP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
            eh.apst_keep = apst_keep;
            const engram_mlock = if (std.c.getenv("TF_DS_ENGRAM_MLOCK")) |v|
                !std.mem.eql(u8, std.mem.span(v), "0")
            else
                gpu.backend == .hip;
            var l1_cache_pct: u8 = 80;
            if (std.c.getenv("TF_DS_ENGRAM_L1_CACHE_PCT")) |v| {
                const s = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
                if (s.len > 0) {
                    const p = std.fmt.parseInt(u8, s, 10) catch return error.BadSetting;
                    if (p > 100) return error.BadSetting;
                    l1_cache_pct = p;
                }
            }
            var host_locked_bytes: usize = 0;
            if (engram_mlock) {
                // Fault and mlock EngramHost + AIO rings BEFORE hostMemInfo so headroom reflects true physical RAM.
                host_locked_bytes += eh.lockMemory();
                if (m.aio) |x| host_locked_bytes += x.lockMemory();
                if (m.paio) |x| host_locked_bytes += x.lockMemory();
            }
            var req_cache_mib: usize = 0;
            var rank_env_buf: [48]u8 = undefined;
            const rank_env_val: ?[]const u8 = if (std.fmt.bufPrint(&rank_env_buf, "TF_DS_ENGRAM_ROW_CACHE_MIB_R{d}\x00", .{o.rank})) |rn|
                (if (std.c.getenv(@ptrCast(rn.ptr))) |p| blk: {
                    const s = std.mem.span(p);
                    break :blk if (s.len > 0) s else null;
                } else null)
            else |_| null;
            const base_env_val: ?[]const u8 = if (std.c.getenv("TF_DS_ENGRAM_ROW_CACHE_MIB")) |p| blk: {
                const s = std.mem.span(p);
                break :blk if (s.len > 0) s else null;
            } else null;
            if (rank_env_val orelse base_env_val) |sv| {
                req_cache_mib = std.fmt.parseInt(usize, sv, 10) catch return error.BadSetting;
            }
            var pin_scales = if (std.c.getenv("TF_DS_ENGRAM_PIN_SCALES")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false;
            var cache_bytes: usize = req_cache_mib << 20;
            var pin_bytes: usize = 0;
            if (pin_scales) {
                const cmap = eh.colsMap();
                for (c.engram_layers.slice(), 0..) |li, j| {
                    if (j >= engram.max_layers) break;
                    if (m.tables.?.layers.get(li)) |t| {
                        if (t.format == .int8row and t.row_s <= 4 and cmap.len > 0) {
                            var sp_buf: [4]engram.RowSpan = undefined;
                            for (eh.hasher.rankRowSpans(j, cmap, t.rows, &sp_buf)) |sp_r| {
                                if (sp_r.hi > sp_r.lo) pin_bytes += @as(usize, @intCast(sp_r.hi - sp_r.lo)) * t.row_s;
                            }
                        }
                    }
                }
            }
            if (gpu.backend == .hip and (pin_scales or cache_bytes > 0)) {
                if (hostMemInfo(io)) |hm| {
                    var res_gib: f64 = 6.0;
                    if (std.c.getenv("TENSORFOLD_MEMORY_RESERVE_GIB")) |rv| {
                        const s = std.mem.trim(u8, std.mem.span(rv), " \t\r\n");
                        if (s.len > 0) {
                            const parsed = std.fmt.parseFloat(f64, s) catch 6.0;
                            if (std.math.isFinite(parsed) and parsed >= 0) res_gib = parsed;
                        }
                    }
                    // On rank 0 with text_image, reserve 768 MiB for the W8A8 ViT vision tower (~636 MiB on device) loaded after Model.open.
                    const vit_margin: u64 = if (o.rank == 0 and o.modalities == .text_image) (768 << 20) else 0;
                    const res_bytes: u64 = @intFromFloat(@round(res_gib * @as(f64, 1 << 30)));
                    const floor = res_bytes +| vit_margin;
                    const headroom: usize = @intCast(hm.nonCma() -| floor);
                    if (pin_scales and pin_bytes > headroom) {
                        std.log.warn("dsv41: rank {d} disabling ENGRAM_PIN_SCALES ({d:.0} MiB > {d:.0} MiB headroom above reserve)", .{ o.rank, @as(f64, @floatFromInt(pin_bytes)) / (1 << 20), @as(f64, @floatFromInt(headroom)) / (1 << 20) });
                        pin_scales = false;
                        pin_bytes = 0;
                    }
                    const rem = headroom -| pin_bytes;
                    if (cache_bytes > rem) {
                        std.log.warn("dsv41: rank {d} clamping ENGRAM_ROW_CACHE_MIB {d} -> {d} MiB to preserve reserve", .{ o.rank, req_cache_mib, rem >> 20 });
                        cache_bytes = rem;
                    }
                }
            }
            const t_ec = std.Io.Timestamp.now(io, .awake);
            const cmap = eh.colsMap();
            const k = cmap.len;
            m.engram_cache = try engram_cache.EngramCache.initCols(
                gpa,
                io,
                c.engram_layers.slice(),
                &m.tables.?,
                &eh.hasher,
                cmap,
                round.max_rows * k,
                m.prefill_chunk * k,
                .{ .row_cache_bytes = cache_bytes, .pin_scales = pin_scales, .mlock = engram_mlock, .l1_cache_pct = l1_cache_pct },
            );
            eh.cache = m.engram_cache;
            const ec = m.engram_cache.?;
            const total_locked_bytes = host_locked_bytes + ec.totalLockedBytes();
            const load_ms = @as(f64, @floatFromInt(t_ec.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
            const post_nc = if (hostMemInfo(io)) |hm| @as(f64, @floatFromInt(hm.nonCma())) / @as(f64, 1 << 30) else 0.0;
            std.log.info("dsv41: rank {d} engram accel ready (pin_scales {d:.1} MiB, row_cache {d:.1} MiB [L0={d:.1}/L1={d:.1} MiB, {d}%] / {d} slots, mlock {d:.1} MiB, dedup=on, apst_keep={}, init {d:.1} ms, NonCmaAvail {d:.2} GiB)", .{
                o.rank,
                @as(f64, @floatFromInt(ec.totalPinBytes())) / (1 << 20),
                @as(f64, @floatFromInt(ec.totalCacheBytes())) / (1 << 20),
                @as(f64, @floatFromInt(ec.layerCacheBytes(0))) / (1 << 20),
                @as(f64, @floatFromInt(ec.layerCacheBytes(1))) / (1 << 20),
                l1_cache_pct,
                ec.totalCacheSlots(),
                @as(f64, @floatFromInt(total_locked_bytes)) / (1 << 20),
                apst_keep,
                load_ms,
                post_nc,
            });
        }
        errdefer if (m.engram_cache) |x| x.deinit();
        m.host_pos = try a.alloc(i64, m.prefill_chunk);
        m.ids64 = try a.alloc(i64, m.prefill_chunk);
        m.vocab = sp.world * m.w.head.n;
        m.logits = try a.alloc(f32, round.max_rows * m.vocab);
        m.head_meta_host = try a.alloc(u32, sp.world * round.max_rows * 128);
        m.hin = try hin_tap.Tap.fromEnv(gpa, io, d, c, o.rank, o.world);
        m.eng.hin_tap = m.hin;
        return m;
    }

    pub fn close(m: *Model) void {
        m.joinAhead();
        m.stream.synchronize() catch {};
        if (m.hin) |ht| {
            ht.close();
            m.hin = null;
            m.eng.hin_tap = null;
        }
        if (m.img_buf) |*b| b.free();
        if (m.window_l) |*b| b.free();
        if (m.window_g) |*b| b.free();
        m.spans.deinit(m.gpa);
        if (m.graphs) |*g| g.deinit();
        if (m.pgraphs) |*g| g.deinit();
        if (m.timer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        if (m.ptimer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        m.rd.deinit(&m.eng);
        if (m.aio) |x| x.deinit();
        if (m.paio) |x| x.deinit();
        if (m.engram_cache) |x| {
            const st = x.stats();
            if (st.lookups > 0) {
                const denom = @as(f64, @floatFromInt(st.lookups));
                std.log.info("dsv41: engram accel stats: lookups={d} cache_hit={d} ({d:.1}%) dedup={d} ({d:.1}%) disk_rows={d} ({d:.1}%) pin_scales={d}", .{
                    st.lookups,
                    st.cache_hits,
                    100.0 * @as(f64, @floatFromInt(st.cache_hits)) / denom,
                    st.dedup_hits,
                    100.0 * @as(f64, @floatFromInt(st.dedup_hits)) / denom,
                    st.disk_rows,
                    100.0 * @as(f64, @floatFromInt(st.disk_rows)) / denom,
                    st.pin_scale_hits,
                });
            }
            x.deinit();
        }
        if (m.eh) |*eh| eh.unlockMemory();
        if (m.epool) |p| p.deinit(m.gpa);
        if (m.tables) |*t| t.close();
        m.blas.close();
        m.arena.deinit();
        m.rope_buf.free();
        m.unloadKernels();
        if (gpu.features.verbs_rdma) if (m.ring) |r| {
            r.stop();
            r.destroy(m.gpa);
        };
        if (m.rdma_mod) |*x| x.unload();
        m.coll.close();
        m.fan.close();
        m.w.deinit();
        m.cache_file.close(m.io);
        m.ix.deinit();
        m.cache_dir.close(m.io);
        if (gpu.backend == .hip) m.kit.deinit();
        m.staging.deinit();
        m.stream.deinit();
        m.host.deinit();
        m.gpa.destroy(m);
    }

    /// Every kernel set this rank holds, in reverse load order (on HIP the sets' functions are the kit's: their unload
    /// leaves its modules, which close() releases last).
    fn unloadKernels(m: *Model) void {
        m.ex.unload();
        m.ops.unload();
        m.set.deinit();
    }

    /// This rank's side of the peers' handshake (coll.Identity): the kit, the modalities, and the settings that decide
    /// which collectives it issues and their sizes, as text in `buf`.
    fn identity(m: *const Model, o: Options, buf: []u8) !coll.Identity {
        var id: coll.Identity = .{ .rank = o.rank, .world = o.world, .kit_abi = 0, .kit_sha256 = @splat('0'), .modalities = @intFromEnum(o.modalities), .plan = "" };
        if (gpu.backend == .hip) {
            id.kit_abi = gpu.kit.abi_version;
            id.kit_sha256 = m.kit.manifest_sha256;
        }
        // (not the rank caches: each rank's file name carries its own content key, rank{r}of{w}-<key>.bin, so no part
        // of it is common to the ranks; the inputs' one bundle is checked per box against its pinned manifest hash,
        // serve.conf BUNDLE_SHA256)
        var nb: [32]u8 = undefined;
        // and the served launch's identity (serve_lib.sh hands both ranks the same values; "-" off a served launch): the
        // deployed commit, the inputs bundle's manifest hash (the checkpoint's config, tokenizer and chat template, the
        // rank caches) and serve.conf's hash, each a 16-hex prefix; the KV caches' formats; strict mode
        const strict = if (gpu.backend == .hip) m.kit.strict else false;
        var ob: [128]u8 = undefined;
        id.plan = try planText(buf, .{
            .drafts = o.drafts,
            .engram = m.cfg.engram_layers.slice().len > 0,
            .graphs = o.graphs,
            .pool = o.pool,
            .context = m.context_cap,
            .streams = o.streams,
            .round_rows = o.round_rows,
            .replay_floor = prompt.replay_floor,
            .aux = m.aux_which.name(&nb),
            .gather = try gatherOrderFor(&ob, m.split_min, m.split_zip, m.phase_timer, m.prefill_chunk),
            .engram_rows = m.engram_rows,
            .deploy = launchId("TF_DS_DEPLOY"),
            .bundle = launchId("TF_DS_BUNDLE"),
            .conf = launchId("TF_DS_CONF"),
            .strict = strict,
            .disk = o.disk,
            .override = m.override_id,
            .hc_inline = tri_hc.inline_mix,
            .engram_shard = m.engram_shard,
            .decode_direct = m.decode_direct,
            .moe_bf16 = fitq_experts.prefill_down_bf16,
            .idx_approx = prompt.index_approx_mode,
            .image_rows = o.image_rows,
        });
        return id;
    }

    /// Rank-neutral identifier for TF_DS_WEIGHT_OVERRIDE (replaces `rank<N>` in basename with `rankX` so rank 0 and
    /// rank 1 agree in the handshake and sf-disk seed while isolating overridden runs from stock runs).
    pub fn normalizeOverrideId(a: std.mem.Allocator, path: []const u8, rank: u32) ![]u8 {
        const base = std.fs.path.basename(path);
        var needle_buf: [24]u8 = undefined;
        const needle = try std.fmt.bufPrint(&needle_buf, "rank{d}", .{rank});
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < base.len) {
            if (std.mem.startsWith(u8, base[i..], needle)) {
                try out.appendSlice(a, "rankX");
                i += needle.len;
            } else {
                const ch = base[i];
                try out.append(a, if (std.ascii.isWhitespace(ch)) '_' else ch);
                i += 1;
            }
        }
        return out.toOwnedSlice(a);
    }

    /// TF_DS_HC_INLINE into tri_hc.inline_mix, before identity puts it in the plan text: the one value the rounds run.
    fn resolveHcInline() error{BadSetting}!bool {
        tri_hc.inline_mix = try tri_hc.inlineSetting(if (std.c.getenv(tri_hc.inline_env)) |v| std.mem.span(v) else null);
        return tri_hc.inline_mix;
    }

    pub const PlanParts = struct {
        drafts: bool,
        engram: bool,
        graphs: bool,
        pool: usize,
        context: usize = 0, // " context=N" after pool= only when below the pool (0: the pool)
        streams: usize,
        round_rows: usize,
        replay_floor: bool,
        aux: []const u8,
        gather: []const u8,
        engram_rows: bool,
        deploy: []const u8,
        bundle: []const u8,
        conf: []const u8,
        strict: bool,
        disk: bool, // sf-disk: " disk=1" at the end, only when on (the text is the stock one when off)
        override: []const u8 = "", // TF_DS_WEIGHT_OVERRIDE (rank-neutral basename): " override=<id>", only when set
        hc_inline: bool = false, // TF_DS_HC_INLINE (tri_hc.inline_mix): " hc_inline=1", only when on
        engram_shard: engram.Shard = .contiguous, // TF_DS_ENGRAM_SHARD: " engram_shard=interleaved" only when interleaved
        decode_direct: bool = true, // TF_DS_DECODE_DIRECT=0: " decode_direct=0" only when explicitly disabled
        moe_bf16: bool = false, // TF_DS_MOE_PREFILL_BF16=1: " moe_bf16=1" only when enabled
        idx_approx: u8 = 0, // TF_DS_INDEX_APPROX=1..5: " idx_approx=M" only when enabled
        image_rows: usize = image_rows_default, // " image_tokens=N" last, only when not the default
    };

    /// The handshake's plan text (identity), in `buf`.
    pub fn planText(buf: []u8, p: PlanParts) ![]u8 {
        var cb: [32]u8 = undefined;
        const ctx = if (p.context != 0 and p.context != p.pool) try std.fmt.bufPrint(&cb, " context={d}", .{p.context}) else "";
        var ib: [32]u8 = undefined;
        const img = if (p.image_rows != image_rows_default) try std.fmt.bufPrint(&ib, " image_tokens={d}", .{p.image_rows}) else "";
        var ab: [24]u8 = undefined;
        const apx = if (p.idx_approx != 0) try std.fmt.bufPrint(&ab, " idx_approx={d}", .{p.idx_approx}) else "";
        return std.fmt.bufPrint(buf, "drafts={} engram={} graphs={} pool={d}{s} streams={d} round_rows={d} chunk_rows={d} replay_floor={} aux={s} {s} engram_rows={} deploy={s} bundle={s} conf={s} kv={s} strict={}{s}{s}{s}{s}{s}{s}{s}{s}{s}", .{
            p.drafts,       p.engram, p.graphs,  p.pool,  ctx, p.streams,  p.round_rows, chunk_rows,
            p.replay_floor, p.aux,    p.gather,  p.engram_rows, p.deploy, p.bundle, p.conf,
            kv_format,      p.strict, if (p.disk) " disk=1" else "",
            if (p.override.len > 0) " override=" else "", p.override,
            if (p.hc_inline) " hc_inline=1" else "",
            if (p.engram_shard == .interleaved) " engram_shard=interleaved" else "",
            if (!p.decode_direct) " decode_direct=0" else "",
            if (p.moe_bf16) " moe_bf16=1" else "",
            apx,
            img,
        });
    }

    /// The settings that decide the order of a prompt chunk's gathers, for the handshake (two ranks that differ in them
    /// would issue the same gathers in different orders, which the wire sees as a stall or a Mismatch only later): the
    /// split, the zip, the chunk buffers' rows, the phase timer (a timed chunk runs its halves apart) and the frames'
    /// protocol.
    pub fn gatherOrderFor(buf: []u8, split_min: usize, split_zip: bool, phase_timer: bool, prefill_chunk: usize) ![]u8 {
        const caps = chunkCapsFor(split_min, prefill_chunk);
        return std.fmt.bufPrint(buf, "prefill_split={d} prefill_zip={} chunk_caps={d}/{d} phase_timer={} frames={d}", .{ split_min, split_zip, caps[0], caps[1], phase_timer, frame_protocol });
    }

    pub fn gatherOrder(buf: []u8, split_min: usize, split_zip: bool, phase_timer: bool) ![]u8 {
        return gatherOrderFor(buf, split_min, split_zip, phase_timer, chunk_rows);
    }

    /// The KV caches' formats (fixed in this build): the window rings bf16 after an FP8 quant-dequant, the compressed
    /// latents and the indexer's keys FP4 with scales.
    const kv_format = "win-fp8qd,cmp-fp4,idx-fp4";

    /// A launch identity from the environment (launchWord).
    fn launchId(name: [*:0]const u8) []const u8 {
        return launchWord(if (std.c.getenv(name)) |v| std.mem.span(v) else null);
    }

    /// At most 16 characters up to the first space (one key=value token of the plan), "-" when unset or empty.
    fn launchWord(v: ?[]const u8) []const u8 {
        const s = v orelse return "-";
        const end = @min(16, std.mem.indexOfScalar(u8, s, ' ') orelse s.len);
        return if (end == 0) "-" else s[0..end];
    }

    /// TP2's RDMA ring for the decode gathers: created on both ranks, the queue-pair infos exchanged over NCCL,
    /// connected, and started once both are (an all-gather as the barrier).
    pub fn openRing(gpa: std.mem.Allocator, d: *const gpu.Driver, k: rdma.Kernels, devices: []const []const u8, rank: u32, comm: *const coll.Coll, stream: gpu.Stream) !*rdma.Ring {
        if (comm.world != 2) return error.NotTwoRanks;
        const r = try rdma.Ring.create(gpa, d, k, devices, rank, 2, .{ .max_bytes = ring_bytes, .gid_index = try rdma.servedGidIndex() });
        errdefer r.destroy(gpa);
        const per = @sizeOf(rdma.Info);
        const mine = [2]rdma.Info{ r.info(0), r.info(1) };
        var dev = try gpu.DeviceBuffer.alloc(d, 3 * 2 * per);
        defer dev.free();
        try dev.upload(0, std.mem.sliceAsBytes(&mine));
        try comm.allGather(.at(.ring_setup, 0), dev.ptr, dev.ptr + 2 * per, 2 * per, .u8, stream);
        try stream.synchronize();
        var all: [2][2]rdma.Info = undefined;
        try dev.download(2 * per, std.mem.sliceAsBytes(&all));
        try r.connect(&.{ all[0][rank], all[1][rank] });
        // every queue pair ready on both ranks before either sends
        try comm.allGather(.at(.ring_setup, 1), dev.ptr, dev.ptr + 2 * per, 1, .u8, stream);
        try stream.synchronize();
        try r.start();
        return r;
    }

    /// The link to the other rank (rank 0's to rank 1, rank 1's to rank 0).
    pub fn peer(m: *const Model) link.Link {
        return m.fan.links[0].?;
    }

    /// Rank 0's links to its followers: rank 1's, or ranks 1-3's on the four-node split.
    pub fn followers(m: *const Model) []const ?link.Link {
        return m.fan.links[0 .. m.world - 1];
    }

    /// Whether this rank's device failed for good: a call saw a sticky fault (gpu.health) or the stream's query fails.
    pub fn contextFailed(m: *Model) bool {
        if (gpu.health() != null) return true;
        _ = m.stream.done() catch return true;
        return false;
    }

    pub fn drafting(m: *const Model) bool {
        return m.dr != null;
    }

    // -- the primitives (both ranks, in the same order) ----------------------------------------------------------

    /// A stream's prompt is about to fill pool slot `slot`, its compressed rows in its extent from position `base`.
    /// Wait for the next chunk's Engram read-ahead, if one runs (before the prompt it reads changes or goes).
    pub fn joinAhead(m: *Model) void {
        if (m.ahead) |th| th.join();
        m.ahead = null;
        m.ahead_planned = false;
    }

    /// Whether the chunk at `start` of n rows has its Engram rows planned by the chunk before (a split chunk then reads
    /// its first Engram layer's rows a layer early, which moves that layer's gathers). Rank 0 sends it with the chunk:
    /// a rank's own plan is reset by the frames it gets between chunks and would order the gathers differently.
    pub fn preRead(m: *const Model, start: usize, n: usize) bool {
        return m.ahead_planned and m.eh != null and m.eh.?.ahead_start == start and m.eh.?.ahead_n == n;
    }

    /// A kept prompt state's own bytes (the prompt cache's snapshots; the compressed plane stays in the stream's
    /// extent): one slot's window ring of every layer and positional stores of every ratio-2 layer.
    pub fn snapBytes(m: *const Model) usize {
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var n: usize = m.rings.len * m.eng.ringBytes();
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            if (k != 0) n += pb;
            if (sc != 0) n += pb;
        }
        return n;
    }

    /// Slot `slot`'s own state into `buf` (save: true) or back from it, in the stream's order (no wait): with the
    /// extent's compressed rows, the state a prompt pass stands in at a chunk end.
    pub fn snapCopy(m: *Model, slot: usize, buf: u64, save: bool) !void {
        if (save and m.snap_mid_at != 0 and m.snap_mid_slot == slot and m.snap_mid_buf != 0) {
            try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, buf, m.snap_mid_buf, m.snapBytes());
            return;
        }
        const rb = m.eng.ringBytes();
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var at = buf;
        for (m.rings) |r| {
            try m.copyState(r + slot * rb, at, rb, save);
            at += rb;
        }
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            for ([_]u64{ k, sc }) |live| if (live != 0) {
                try m.copyState(live + slot * pb, at, pb, save);
                at += pb;
            };
        }
    }

    /// Byte offset inside a `snapCopy` buffer where layer `target_li`'s `raw_kv`/`raw_score` begin.
    fn snapRawOffset(m: *const Model, target_li: usize) usize {
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var off: usize = m.rings.len * m.eng.ringBytes();
        for (m.caches.raw_kv[0..target_li], m.caches.raw_score[0..target_li]) |k, sc| {
            if (k != 0) off += pb;
            if (sc != 0) off += pb;
        }
        return off;
    }

    /// Captures layer `li`'s live ring + optional `raw_kv`/`raw_score` into `m.snap_mid_buf` right after half A finishes
    /// layer `li` attention (before half B overwrites them).
    fn captureMidSnapLayer(m: *Model, li: usize) !void {
        const rb = m.eng.ringBytes();
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        const slot = m.fill_slot;
        try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.snap_mid_buf + li * rb, m.rings[li] + slot * rb, rb);
        var off = m.snapRawOffset(li);
        for ([_]u64{ m.caches.raw_kv[li], m.caches.raw_score[li] }) |live| if (live != 0) {
            try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.snap_mid_buf + off, live + slot * pb, pb);
            off += pb;
        };
    }

    /// Captures decoder layers' untouched rings `[cut..L)` and `raw_kv`/`raw_score` `[cut..L)` (with layer `cut`'s
    /// updated right after half A's `replayCut`) into `m.snap_mid_buf`, sealing the exact mid-split snapshot at `at`.
    fn captureMidSnapTail(m: *Model, cut: usize, at: usize) !void {
        const rb = m.eng.ringBytes();
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        const slot = m.fill_slot;
        for (cut..m.rings.len) |li| {
            try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.snap_mid_buf + li * rb, m.rings[li] + slot * rb, rb);
        }
        var off = m.snapRawOffset(cut);
        for (m.caches.raw_kv[cut..m.eng.c.layers], m.caches.raw_score[cut..m.eng.c.layers]) |k, sc| {
            for ([_]u64{ k, sc }) |live| if (live != 0) {
                try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, m.snap_mid_buf + off, live + slot * pb, pb);
                off += pb;
            };
        }
        m.snap_mid_slot = slot;
        m.snap_mid_at = at;
    }

    /// The compressed rows of positions [0, at) of the extent at `from` copied into the extent at `to` (a kept prompt
    /// resumed in another extent while a live stream holds its own), in the stream's order: every kv-source layer's
    /// codes and scales and its index keys, the rows view() places at those positions.
    pub fn copyExtent(m: *Model, from: usize, to: usize, at: usize) !void {
        const c = m.eng.c;
        const cs = &m.caches;
        for (m.eng.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (from % r != 0 or to % r != 0 or at % r != 0) return error.BadView;
            const n = at / r;
            try m.copySpan(cs.comp_codes[i], from / r, to / r, n, c.head_dim / 2);
            try m.copySpan(cs.comp_scales[i], from / r, to / r, n, c.head_dim / 16);
            if (lay.idx_wk != null) {
                try m.copySpan(cs.idx_codes[i], from / r, to / r, n, c.index_head_dim / 2);
                try m.copySpan(cs.idx_scales[i], from / r, to / r, n, c.index_head_dim / 32);
            }
        }
    }

    fn copySpan(m: *Model, plane: u64, from: usize, to: usize, n: usize, row: usize) !void {
        const d = m.ctx.d;
        try gpu.copyD2DAsync(d, m.stream.handle, plane + to * row, plane + from * row, n * row);
    }

    fn copyState(m: *Model, live: u64, kept: u64, bytes: usize, save: bool) !void {
        const d = m.ctx.d;
        const dst = if (save) kept else live;
        const src = if (save) live else kept;
        try gpu.copyD2DAsync(d, m.stream.handle, dst, src, bytes);
    }

    /// Each layer's gate_bias_vl (f32 [experts], the checkpoint's extra file) on the device: Gate.forward's bias at
    /// image-span positions.
    fn loadVisionBias(m: *Model, path: []const u8) !void {
        const core = @import("core");
        var f = try core.safetensors.File.open(m.gpa, m.io, path);
        defer f.close(m.io);
        var nb: [64]u8 = undefined;
        for (m.w.layers, 0..) |*lay, i| {
            const t = f.get(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias_vl", .{i})) orelse return error.MissingVisionBias;
            if (!t.is(.f32, &.{m.cfg.experts})) return error.BadVisionBias;
            const dst = try m.arena.take(t.bytes.len);
            const tmp = try m.gpa.dupe(u8, t.bytes); // (a copy out of the file mapping first: see vit.zig)
            defer m.gpa.free(tmp);
            try gpu.copyH2D(m.ctx.d, dst, tmp);
            lay.gate_b_vl = dst;
        }
    }

    /// A request's image rows at most (HIP: what its open reserved, Options.image_rows; CUDA grows its buffer instead).
    pub fn imageRowsCap(m: *const Model) ?usize {
        return if (gpu.backend == .hip) m.image_rows else null;
    }

    /// Prepares `img_buf` for `total_bytes` of image rows and synchronizes `m.stream` once before incremental writes.
    pub fn prepareImages(m: *Model, total_bytes: usize) !void {
        if (total_bytes == 0) return;
        if (m.img_buf == null or m.img_buf.?.len < total_bytes) {
            if (m.imageRowsCap() != null) return error.TooManyImageRows; // HIP never reallocates (both ranks alike)
            if (m.img_buf) |*b| b.free();
            m.img_buf = null;
            m.img_buf = try gpu.DeviceBuffer.alloc(m.ctx.d, total_bytes);
        }
        try m.stream.synchronize();
    }

    /// Uploads a contiguous slice of image rows at byte offset `off` into `img_buf` (after `prepareImages`).
    /// On HIP uses the non-blocking `m.staging` ring on `m.stream` so H2D overlaps with the off-thread encoder.
    pub fn putImagesSlice(m: *Model, off: usize, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        const dst = m.img_buf.?.ptr + off;
        if (gpu.backend == .hip) {
            try m.staging.upload(m.stream, dst, bytes);
            return;
        }
        try gpu.copyH2D(m.ctx.d, dst, bytes);
    }

    /// The filling prompt's image spans (absolute positions, in order) and their rows bf16 [tokens, hidden] from the
    /// host, after fillBegin and before its chunks.
    pub fn setImages(m: *Model, spans: []const prompt.Span, rows: []const u8) !void {
        if (rows.len > 0) {
            try m.prepareImages(rows.len);
            try gpu.copyH2D(m.ctx.d, m.img_buf.?.ptr, rows);
        }
        try m.setSpans(spans);
    }

    /// The filling prompt's image spans over the rows already in img_buf (a pass resumed after a cut-in; setImages).
    pub fn setSpans(m: *Model, spans: []const prompt.Span) !void {
        m.spans.clearRetainingCapacity();
        try m.spans.appendSlice(m.gpa, spans);
        m.ch.spans = m.spans.items;
        m.ch.img_rows = if (m.img_buf) |b| b.ptr else 0;
    }

    pub fn fillBegin(m: *Model, slot: usize, base: usize) !void {
        if (slot >= m.streams) return error.BadSlot;
        m.spans.clearRetainingCapacity();
        m.ch.spans = &.{};
        m.view = try m.caches.view(&m.eng, slot, base);
        for (m.rings, m.ring_view) |r, *v| v.* = r + slot * m.eng.ringBytes();
        m.fill_slot = slot;
        m.snap_mid_at = 0;
    }

    /// The prompt's chunk of n rows from position `start` (seq: the stream's ids through the chunk's end) through every
    /// layer with the served bounded replay (replay = the prompt's length - the window: an encoder-only chunk stops at
    /// the decoder's first layer). A chunk that reaches the head leaves the logits of its last row in ch.head_g and,
    /// drafting, its DSpark taps absorbed into the slot's drafter rings. True when it reached the head. pre_read: rank
    /// 0's preRead for this chunk, which its frame carries to every rank (it orders a split chunk's Engram gathers).
    pub fn fillChunk(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, pre_read: bool) !bool {
        if (n == 0 or n > m.prefill_chunk or seq.len != start + n) return error.BadChunk;
        if (m.split_min > 0) {
            const s = splitAt(n, replay -| start, m.ch.cap, m.ch2.?.cap) orelse 0;
            if (s >= m.split_min or n > m.ch.cap) {
                if (s == 0) return error.ChunkTooLong;
                if (m.ptimer == null and m.split_zip) return m.fillSplit(seq, start, n, s, replay, pre_read);
                // a profile times the halves one after the other, each with fillChunk's phases (and without the zip
                // they run so, for comparing its results)
                _ = try m.fillWhole(seq[0 .. start + s], start, s, replay);
                return m.fillWhole(seq, start + s, n - s, replay);
            }
        }
        return m.fillWhole(seq, start, n, replay);
    }

    /// Where fillSplit cuts a chunk of n rows whose first `enc` rows are before the replay cut: near n / 2, the first
    /// half encoder-only (<= enc) and each half within its chunk's rows; on a multiple of 128 rows (the window) when
    /// one fits, else of 4 (the compressor's ratio; even, so the second half's cut keeps its parity and the positions
    /// view after it stays 16-byte aligned). Null when no cut fits.
    pub fn splitAt(n: usize, enc: usize, cap_a: usize, cap_b: usize) ?usize {
        const hi = @min(enc, cap_a);
        const lo = n -| cap_b;
        const mid = @min(n / 2, hi);
        if (mid / 128 * 128 >= lo and mid / 128 * 128 > 0) return mid / 128 * 128;
        if (mid / 4 * 4 >= lo and mid / 4 * 4 > 0) return mid / 4 * 4;
        const up = (lo + 3) / 4 * 4;
        return if (up > 0 and up <= hi) up else null;
    }

    /// fillChunk on one Chunk (m.ch), every gather in place.
    fn fillWhole(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize) !bool {
        m.snap_mid_at = 0;
        const e = &m.eng;
        const c = e.c;
        const ch = &m.ch;
        // an image position's id is negative in the sequence (its n-grams dead for Engram): its embedding's id is the
        // image token's, which its span row then replaces
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        var shared: prompt.Shared = .{};
        const pt = m.ptimer;
        if (pt) |t| try t.mark(m.stream, .start);
        try prompt.begin(e, ch, m.ids64[0..n], start, m.host_pos);
        if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        if (pt) |t| try t.mark(m.stream, .embed);
        const taps = m.dr != null;
        var floor: usize = 0;
        var kv_done: ?usize = null;
        // Engram rows read ahead on a thread while the GPU runs the layers before them (the served reader pool's
        // overlap): this chunk's both layers' during the chunk before it (m.ahead), else the first layer's from the
        // chunk's start and the next's once the first is applied
        var ahead = m.startEngramAhead(seq, start, n);
        defer if (ahead) |th| th.join();
        const eff_replay: usize = if (m.hin) |ht| (if (ht.needsFullDecoder(c.layers)) 0 else replay) else replay;
        for (0..c.layers) |li| {
            if (li == c.layers / 2) {
                if (!try prompt.replayCut(e, ch, &m.view, &shared, li, eff_replay, m.host_pos)) {
                    // encoder-only: no synchronize either (as at the chunk's end below), so the next chunk's host steps
                    // run while this one's last layers do; the profile alone waits
                    if (pt) |t| {
                        try m.stream.synchronize();
                        try t.finish();
                    }
                    return false;
                }
                floor = eff_replay;
                kv_done = li;
            }
            if (e.w.layers[li].engram_wkv != null) {
                const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                if (ahead) |th| {
                    th.join();
                    ahead = null;
                }
                if (eh.ahead_err) |err| return err;
                try prompt.engramApply(e, ch, eh, li, seq);
                try m.engramAheadNext(li, seq, start, n, &ahead);
                if (pt) |t| try t.mark(m.stream, .engram);
            }
            try prompt.attnMixes(e, ch, li);
            // a DSpark tap reads the streams after the layer's Engram (_forward_k's order), once the mixes have posted
            // the pending MoE gather into them, as a round takes it: the prompt's arithmetic is then the same whether or
            // not the drafter is loaded (a tap before the mixes posted on its own, which the fused mixes do not match bit
            // for bit, U52)
            if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
            if (pt) |t| try t.mark(m.stream, .mix_attn);
            try prompt.attention(e, ch, &m.view, &shared, li, m.ring_view[li], floor, kv_done != null and kv_done.? == li);
            if (pt) |t| try t.mark(m.stream, .attn);
            try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, li));
            if (pt) |t| try t.mark(m.stream, .gather_a);
            try prompt.ffnMixes(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .mix_ffn);
            try prompt.moe(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .moe);
            try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, li));
            if (pt) |t| try t.mark(m.stream, .gather_m);
            prompt.endLayer(ch);
        }
        try m.finishChunkTail(ch, seq, false, pt);
        // no synchronize: the next chunk's host steps (its first Engram layer's hashing, table reads and decode, ~0.14 s
        // at 2,048 rows) run while this chunk's kernels do; readers of the results (the prompt's logits) synchronize.
        // The profile (--profile 2) times a chunk to its end, so it alone waits.
        if (pt) |t| {
            try m.stream.synchronize();
            try t.finish();
        }
        return true;
    }

    /// Takes ownership of any chunk-planned read-ahead thread matching `(start, n)`, or spawns layer 0 read-ahead.
    fn startEngramAhead(m: *Model, seq: []const i32, start: usize, n: usize) ?std.Thread {
        var ahead: ?std.Thread = m.ahead;
        m.ahead = null;
        m.ahead_planned = false;
        if (m.eh) |*eh| {
            if (ahead != null and (eh.ahead_start != start or eh.ahead_n != n)) {
                ahead.?.join();
                ahead = null;
            }
            if (ahead == null) {
                eh.ahead_start = start;
                eh.ahead_n = n;
                eh.ahead_ready = .{ false, false };
                eh.ahead_err = null;
                ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, m.eng.c, seq, start, n, @as(usize, 0) }) catch null;
            }
        }
        return ahead;
    }

    /// Post-decoder chunk tail shared by `fillWhole` and `fillSplit`: optional window logits dump, NVMe APST wake,
    /// head projection (+ copy to `m.ch.head_g` when `ch` is `m.ch2`), and DSpark tap absorption.
    fn finishChunkTail(m: *Model, ch: *prompt.Chunk, seq: []const i32, copy_head_to_ch0: bool, pt: ?*round.PhaseTimer) !void {
        const e = &m.eng;
        const c = e.c;
        if (m.hin) |ht| {
            if (ht.capture_head) {
                if (ch.pending) {
                    try @import("tri_basic.zig").hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, c.hidden);
                    ch.pending = false;
                }
                try @import("tri_basic.zig").collapseNorm(e.t, ch.h, ch.pre, e.w.norm, ch.x, c.eps, ch.n, c.hidden);
                try ht.recordHeadIn(e, ch.x, ch.n, c.hidden);
            }
            ht.noteDocDone();
        }
        try m.dumpWindow(ch, seq);
        m.wakeEngramNvme();
        try prompt.head(e, ch);
        if (pt) |t| try t.mark(m.stream, .head);
        if (copy_head_to_ch0 and m.ch.head_g != ch.head_g) {
            try gpu.copyD2DAsync(e.d, e.s.handle, m.ch.head_g, ch.head_g, e.world * e.w.head.n * 4);
        }
        if (m.dr) |*dr| {
            const dw = c.hidden;
            for (0..c.dspark_taps.slice().len) |j| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j), dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
    }

    /// fillSplit, once both halves' Engram rows of layer li are uploaded: the next Engram layer's rows, or the next
    /// chunk's, may be read now (on a thread).
    fn engramAheadNext(m: *Model, li: usize, seq: []const i32, start: usize, n: usize, ahead: *?std.Thread) !void {
        const c = m.eng.c;
        const eh = &m.eh.?;
        const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)).?;
        const ne = @min(2, c.engram_layers.slice().len);
        if (j + 1 < ne) {
            if (!eh.ahead_ready[j + 1])
                ahead.* = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, j + 1 }) catch null;
        } else if (m.fill_seq.len > start + n and m.fill_seq.ptr == seq.ptr) {
            const nn = @min(m.prefill_chunk, m.fill_seq.len - start - n);
            eh.ahead_start = start + n;
            eh.ahead_n = nn;
            eh.ahead_ready = .{ false, false };
            eh.ahead_err = null;
            m.ahead_planned = true;
            m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, c, m.fill_seq[0 .. start + n + nn], start + n, nn }) catch null;
        }
    }

    /// A chunk as two halves zipped layer by layer (TF_DS_PREFILL_SPLIT): rows [start, start + s) in m.ch, always
    /// encoder-only (s <= replay - start), and [start + s, start + n) in m.ch2. Every step of a half (its Engram rows,
    /// its gate and attention, its FFN) is followed by the other half's previous gather's end and its own gather's begin
    /// (coll.Coll.gatherBegin / gatherEnd), so each gather moves while the GPU runs the other half's next step; the
    /// steps of a layer run A then B, which keeps the caches' and rings' order. At the replay cut the first half stops
    /// and the second runs on alone as fillWhole does. The rows are fillWhole's (as two chunks of s and n - s rows).
    fn fillSplit(m: *Model, seq: []const i32, start: usize, n: usize, s: usize, replay: usize, pre_read: bool) !bool {
        m.snap_mid_at = 0;
        const e = &m.eng;
        const c = e.c;
        const hs = [2]*prompt.Chunk{ &m.ch, &m.ch2.? };
        const capture_mid = m.snap_mid_buf != 0 and start + n > replay and (start + s) % chunk_rows == 0 and start + s <= replay;
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        hs[1].spans = hs[0].spans;
        hs[1].img_rows = hs[0].img_rows;
        try prompt.begin(e, hs[0], m.ids64[0..s], start, m.host_pos[0..s]);
        try prompt.begin(e, hs[1], m.ids64[s..n], start + s, m.host_pos[s..n]);
        for (hs) |ch| if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        var sh: [2]prompt.Shared = .{ .{}, .{} };
        const taps = m.dr != null;
        // the whole chunk's Engram rows read ahead as fillWhole reads them; each half takes its rows out of them
        // (pre_read, rank 0's preRead from the frame: the chunk before planned them, so they are likely read by now; it
        // moves the first Engram layer's gathers a layer early, so every rank takes rank 0's, never its own)
        var ahead = m.startEngramAhead(seq, start, n);
        defer if (ahead) |th| th.join();
        // the one begun gather: the half queued last's
        var pend: ?coll.Coll.Pending = null;
        const Zip = struct {
            fn next(en: *const prompt.Engine, p: *?coll.Coll.Pending, site: coll.Site, src: u64, dst: u64, count: usize, dtype: coll.DType) !void {
                if (p.*) |q| try en.comm.gatherEnd(q, en.s);
                p.* = try en.comm.gatherBegin(site, src, dst, count, dtype, en.s);
            }
        };
        const cut = c.layers / 2;
        var tq: [2]u64 = .{ 0, 0 }; // a profile's Engram clocks (engramRows to engramGate)
        const halves = prompt.engramHalves(e); // the Engram exchange in two column-half gathers (TP2 on HIP)
        const is_direct_p1 = hs[0].ekg_p1 != 0 and hs[1].ekg_p1 != 0;
        const p1_limit: usize = if (e.comm.slot_cap > 0) e.comm.slot_cap else 36 * 1024 * 1024;
        var early_staged: usize = std.math.maxInt(usize); // Engram layer whose rows/p0/sum/A.p1 ran in layer li-1
        for (0..cut) |li| {
            const lay = e.w.layers[li];
            const next_ew = if (li + 1 < cut) e.w.layers[li + 1].engram_wkv else null;
            const next_chunked_p1 = !is_direct_p1 and halves and next_ew != null and (@max(hs[0].n, hs[1].n) * (next_ew.?.n / 2) * 2 > p1_limit);
            // Zero-stall early Engram schedule: on layer li preceding Engram layer li+1, interleave A.rows/B.rows/
            // A.sum/B.sum and A.p0/B.p0/A.p1 with layer li's attention/MoE steps so every big transfer (A.ga, B.ga,
            // A.p1, B.p1) is covered by >=16 ms compute and tiny Phase-0 (12 MiB) is covered by B.rows/A.sum.
            const early = halves and lay.engram_wkv == null and next_ew != null and !next_chunked_p1 and
                (pre_read or li + 1 != c.engram_layers.slice()[0]);
            if (early) {
                const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                const next_li = li + 1;
                // Step 1 (covers prev_B.gm): A.attnMixes + A.attention + A.rows(li+1) -> begin A.p0
                try prompt.attnMixes(e, hs[0], li);
                if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, hs[0], j);
                try prompt.attention(e, hs[0], &m.view, &sh[0], li, m.ring_view[li], 0, false);
                if (capture_mid) try m.captureMidSnapLayer(li);
                if (ahead) |th| {
                    th.join();
                    ahead = null;
                }
                if (eh.ahead_err) |err| return err;
                tq[0] = try prompt.engramRows(e, hs[0], eh, next_li, seq, true, false);
                const xa0 = prompt.engramXchg(e, hs[0], next_li, 0);
                try Zip.next(e, &pend, .at(.prompt_engram, next_li), xa0.send, xa0.recv, xa0.count, xa0.dtype);
                // Step 2 (covers A.p0): B.rows(li+1) -> end A.p0, begin A.ga(li)
                tq[1] = try prompt.engramRows(e, hs[1], eh, next_li, seq, true, false);
                try m.engramAheadNext(next_li, seq, start, n, &ahead);
                try Zip.next(e, &pend, .at(.prompt_attn, li), hs[0].attnOut(e), hs[0].ga, hs[0].n * c.hidden, .f32);
                // Step 3 (covers A.ga(li)): B.attnMixes + B.attention -> end A.ga(li), begin B.p0
                try prompt.attnMixes(e, hs[1], li);
                if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, hs[1], j);
                try prompt.attention(e, hs[1], &m.view, &sh[1], li, m.ring_view[li], 0, false);
                const xb0 = prompt.engramXchg(e, hs[1], next_li, 0);
                try Zip.next(e, &pend, .at(.prompt_engram, next_li), xb0.send, xb0.recv, xb0.count, xb0.dtype);
                // Step 4 (covers B.p0): A.sum(li+1) -> end B.p0, begin B.ga(li)
                try prompt.engramSum(e, hs[0], next_li);
                try Zip.next(e, &pend, .at(.prompt_attn, li), hs[1].attnOut(e), hs[1].ga, hs[1].n * c.hidden, .f32);
                // Step 5 (covers B.ga(li)): A.ffnMixes + A.moe -> end B.ga(li), begin A.p1
                try prompt.ffnMixes(e, hs[0], li);
                try prompt.moe(e, hs[0], li);
                prompt.endLayer(hs[0]);
                const xa1 = prompt.engramXchg(e, hs[0], next_li, 1);
                try Zip.next(e, &pend, .at(.prompt_engram, next_li), xa1.send, xa1.recv, xa1.count, xa1.dtype);
                // Step 6 (covers A.p1): B.ffnMixes + B.moe -> end A.p1, begin A.gm(li)
                try prompt.ffnMixes(e, hs[1], li);
                try prompt.moe(e, hs[1], li);
                prompt.endLayer(hs[1]);
                try Zip.next(e, &pend, .at(.prompt_moe, li), hs[0].moeOut(e), hs[0].gm, hs[0].n * c.hidden, .f32);
                // Step 7 (covers A.gm(li)): B.sum(li+1) -> end A.gm(li), begin B.gm(li)
                try prompt.engramSum(e, hs[1], next_li);
                try Zip.next(e, &pend, .at(.prompt_moe, li), hs[1].moeOut(e), hs[1].gm, hs[1].n * c.hidden, .f32);
                early_staged = next_li;
                continue;
            }
            if (early_staged == li) {
                // Step 8 (covers prev_B.gm): A.engramPost + A.engramGate + A.attnMixes -> end prev_B.gm, begin B.p1
                try prompt.engramPost(e, hs[0]);
                try prompt.engramGate(e, hs[0], &m.eh.?, li, .halves, &tq[0]);
                try prompt.attnMixes(e, hs[0], li);
                if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, hs[0], j);
                const xb1 = prompt.engramXchg(e, hs[1], li, 1);
                try Zip.next(e, &pend, .at(.prompt_engram, li), xb1.send, xb1.recv, xb1.count, xb1.dtype);
                // Step 9 (covers B.p1): A.attention -> end B.p1, begin A.ga(li)
                try prompt.attention(e, hs[0], &m.view, &sh[0], li, m.ring_view[li], 0, false);
                if (capture_mid) try m.captureMidSnapLayer(li);
                try Zip.next(e, &pend, .at(.prompt_attn, li), hs[0].attnOut(e), hs[0].ga, hs[0].n * c.hidden, .f32);
                // Step 10 (covers A.ga(li)): B.engramPost + B.engramGate + B.attnMixes + B.attention -> end A.ga(li), begin B.ga(li)
                try prompt.engramPost(e, hs[1]);
                try prompt.engramGate(e, hs[1], &m.eh.?, li, .halves, &tq[1]);
                try prompt.attnMixes(e, hs[1], li);
                if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, hs[1], j);
                try prompt.attention(e, hs[1], &m.view, &sh[1], li, m.ring_view[li], 0, false);
                try Zip.next(e, &pend, .at(.prompt_attn, li), hs[1].attnOut(e), hs[1].ga, hs[1].n * c.hidden, .f32);
            } else {
                const chunked_p1 = !is_direct_p1 and halves and lay.engram_wkv != null and (@max(hs[0].n, hs[1].n) * (lay.engram_wkv.?.n / 2) * 2 > p1_limit);
                if (lay.engram_wkv) |ew| {
                    const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                    if (ahead) |th| {
                        th.join();
                        ahead = null;
                    }
                    if (eh.ahead_err) |err| return err;
                    for (hs, &tq) |ch, *t| {
                        t.* = try prompt.engramRows(e, ch, eh, li, seq, halves, true);
                        if (halves) {
                            const x = prompt.engramXchg(e, ch, li, 0);
                            try Zip.next(e, &pend, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
                        } else try Zip.next(e, &pend, .at(.prompt_engram, li), ch.engramOut(e, ew.n), ch.ekg, ch.n * ew.n, .f32);
                    }
                    try m.engramAheadNext(li, seq, start, n, &ahead);
                    if (halves) {
                        if (chunked_p1) {
                            for (hs) |ch| {
                                try prompt.engramSum(e, ch, li);
                                const x0 = try prompt.engramPhase1StagePart(e, ch, li, 0);
                                try Zip.next(e, &pend, .at(.prompt_engram, li), x0.send, x0.recv, x0.count, x0.dtype);
                            }
                            for (hs) |ch| {
                                try prompt.engramPost(e, ch);
                                const x1 = try prompt.engramPhase1StagePart(e, ch, li, 1);
                                if (x1.count > 0) {
                                    try Zip.next(e, &pend, .at(.prompt_engram, li), x1.send, x1.recv, x1.count, x1.dtype);
                                } else if (pend) |q| {
                                    try e.comm.gatherEnd(q, e.s);
                                    pend = null;
                                }
                            }
                        } else {
                            for (hs) |ch| {
                                try prompt.engramSum(e, ch, li);
                                const x = prompt.engramXchg(e, ch, li, 1);
                                try Zip.next(e, &pend, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
                            }
                        }
                    }
                }
                for (hs, &sh, &tq, 0..) |ch, *shh, *t, hi| {
                    if (lay.engram_wkv != null) {
                        if (chunked_p1) {
                            try prompt.engramPhase1Unpack(e, ch, li);
                        } else if (halves) {
                            try prompt.engramPost(e, ch);
                        }
                        try prompt.engramGate(e, ch, &m.eh.?, li, if (chunked_p1) .summed else if (halves) .halves else .whole, t);
                    }
                    try prompt.attnMixes(e, ch, li);
                    if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j); // (after the mixes, U52)
                    try prompt.attention(e, ch, &m.view, shh, li, m.ring_view[li], 0, false);
                    if (capture_mid and hi == 0) try m.captureMidSnapLayer(li);
                    try Zip.next(e, &pend, .at(.prompt_attn, li), ch.attnOut(e), ch.ga, ch.n * c.hidden, .f32);
                }
            }
            for (hs) |ch| {
                try prompt.ffnMixes(e, ch, li);
                try prompt.moe(e, ch, li);
                try Zip.next(e, &pend, .at(.prompt_moe, li), ch.moeOut(e), ch.gm, ch.n * c.hidden, .f32);
                prompt.endLayer(ch);
            }
        }
        // A's cut (its layer-cut mixes and kv source: A's own gathered rows only) while B's last MoE gather moves
        const a_past = try prompt.replayCut(e, hs[0], &m.view, &sh[0], cut, replay, m.host_pos[0..s]);
        if (capture_mid) try m.captureMidSnapTail(cut, start + s);
        if (pend) |q| try e.comm.gatherEnd(q, e.s);
        if (a_past) return error.SplitPastReplay;
        const ch = hs[1];
        if (!try prompt.replayCut(e, ch, &m.view, &sh[1], cut, replay, m.host_pos[s..n])) return false;
        for (cut..c.layers) |li| {
            try prompt.attnMixes(e, ch, li);
            if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j); // (after the mixes, U52)
            try prompt.attention(e, ch, &m.view, &sh[1], li, m.ring_view[li], replay, li == cut);
            try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, li));
            try prompt.ffnMixes(e, ch, li);
            try prompt.moe(e, ch, li);
            try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, li));
            prompt.endLayer(ch);
        }
        try m.finishChunkTail(ch, seq, true, null);
        return true;
    }

    /// Kick a single-block async NVMe read at the end of a prompt chunk (while head + drafter absorb run) so NVMe
    /// APST has already woken up before decode round 0's Layer 1 Engram read.
    fn wakeEngramNvme(m: *Model) void {
        const eh = if (m.eh) |*x| x else return;
        if (!eh.apst_keep) return;
        const aio = eh.aio orelse return;
        const ls = m.eng.c.engram_layers.slice();
        if (ls.len == 0) return;
        const tbl = eh.tables.layers.get(ls[0]) orelse return;
        const cmap = eh.colsMap();
        if (cmap.len == 0) return;
        aio.touchOne(tbl, eh.hasher.offsets[0][cmap[0]]) catch {};
    }

    /// TF_DS_WINDOW_LOGITS=DIR: before the head, every row the chunk took through the decoder (the replay window) gets
    /// its logits, 16 rows at a time as a round's head (a collective: every rank runs it); rank 0 writes
    /// DIR/<k>-<start>-<n>.bin: u32 n, u32 vocab, u64 start, i32 ids[n + 1] (the rows' tokens and the one after them,
    /// -1 past the prompt), f32 logits[n][vocab] in vocabulary order. For comparing two settings teacher-forced.
    fn dumpWindow(m: *Model, ch: *prompt.Chunk, seq: []const i32) !void {
        const dir = m.window_dir orelse return;
        const e = &m.eng;
        const hn = e.w.head.n;
        const world = e.world;
        const vocab = world * hn;
        const n = ch.n;
        const d = m.ctx.d;
        if (m.window_l == null) m.window_l = try gpu.DeviceBuffer.alloc(d, 16 * hn * 4);
        if (m.window_g == null) m.window_g = try gpu.DeviceBuffer.alloc(d, world * 16 * hn * 4);
        const head_bytes = 16 + (n + 1) * 4;
        const bytes = try m.gpa.alignedAlloc(u8, .@"4", head_bytes + n * vocab * 4);
        defer m.gpa.free(bytes);
        const logits = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(bytes[head_bytes..])));
        const blk = try m.gpa.alloc(f32, world * 16 * hn);
        defer m.gpa.free(blk);
        var r0: usize = 0;
        while (r0 < n) : (r0 += 16) {
            const rows = @min(16, n - r0);
            try prompt.windowLogits(e, ch, r0, rows, try m.window_l.?.at(0), try m.window_g.?.at(0));
            try m.stream.synchronize();
            try gpu.copyD2H(d, std.mem.sliceAsBytes(blk[0 .. world * rows * hn]), try m.window_g.?.at(0));
            for (0..rows) |r| for (0..world) |k| {
                @memcpy(logits[(r0 + r) * vocab + k * hn ..][0..hn], blk[(k * rows + r) * hn ..][0..hn]);
            };
        }
        m.window_k += 1;
        if (m.rank != 0) return;
        std.mem.writeInt(u32, bytes[0..4], @intCast(n), .little);
        std.mem.writeInt(u32, bytes[4..8], @intCast(vocab), .little);
        std.mem.writeInt(u64, bytes[8..16], ch.start, .little);
        for (0..n + 1) |i| {
            const p = ch.start + i;
            const id: i32 = if (p < seq.len) seq[p] else -1;
            std.mem.writeInt(i32, bytes[16 + i * 4 ..][0..4], id, .little);
        }
        var name: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&name, "{s}/{d:0>3}-{d}-{d}.bin", .{ dir, m.window_k, ch.start, n });
        try std.Io.Dir.cwd().writeFile(m.io, .{ .sub_path = path, .data = bytes });
    }

    /// The prompt's logits (its last row's, the ranks' columns in rank order) after a fill's last chunk.
    pub fn promptLogits(m: *const Model) u64 {
        return m.ch.head_g;
    }

    /// Whether the loaded kit supports the requested round head mode (`argmax` / `topk64` need Phase 9B glue kernels).
    pub fn canHeadMode(m: *const Model, mode: round.HeadMode) bool {
        return switch (mode) {
            .full => true,
            .argmax => m.ops.head_argmax_local != null,
            .topk64 => m.ops.head_topk64_local != null,
        };
    }

    /// One round over every stream's window (rows.windows, each with its stream's slot and extent), then each window
    /// whose stream drafts has its rows' taps absorbed into its slot's drafter rings at its positions (the served
    /// eager absorb: rows past the ones the round keeps sit where the drafter never reads, and the next window
    /// overwrites them). absorb[i]: window i's stream drafts.
    pub fn verify(m: *Model, rows: round.Rows, absorb: []const bool, head_mode: round.HeadMode) !void {
        const e = &m.eng;
        m.rd.head_mode = head_mode;
        if (m.prof) try m.stream.synchronize(); // (the GPU idle, so the issue time shows whether the host keeps it fed)
        const t0 = m.now();
        try round.forward(e, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*x| x else null, &.{}, rows, m.context_cap, null, if (m.graphs) |*g| g else null);
        if (m.prof) {
            m.t_enqueue = m.now() - t0;
            try m.stream.synchronize();
            m.t_forward = m.now() - t0;
            if (m.timer) |t| try t.finish();
            if (m.rd.clk != 0) {
                var h: [1 + 2 * round.Round.max_clocks]u64 = undefined;
                const d = m.ctx.d;
                try gpu.copyD2H(d, std.mem.sliceAsBytes(&h), m.rd.clk);
                const n = @min(h[0], round.Round.max_clocks);
                for (1..n) |i| {
                    const tag = h[2 + 2 * i] & 0xff;
                    m.clk_ph[tag] += h[1 + 2 * i] -% h[1 + 2 * (i - 1)];
                    m.clk_cnt[tag] += 1;
                }
                m.clk_rounds += 1;
            }
        }
        const t1 = m.now();
        if (m.dr) |*dr| {
            const wins = rows.windows orelse return error.BadRound;
            var items: [max_streams]draft.Item = undefined;
            var n: usize = 0;
            for (wins, absorb) |win, yes| {
                if (!yes) continue;
                items[n] = .{ .slot = @intCast(rows.slots.?[win.row]), .taps = m.rd.taps + win.row * dr.taps_w * 2, .n = win.n, .start = @intCast(rows.pos[win.row]) };
                n += 1;
            }
            if (n > 0) try dr.absorbMany(e, &m.ch, &m.dpool.?, items[0..n]);
        }
        try m.stream.synchronize();
        // a gather inside the round that gave up (a captured proxy gather past its deadline: its stretch ran on with
        // the peer's half missing) fails the round here, before any of its logits are read
        try m.coll.check();
        // Wake NVMe APST right as the target round finishes so the ~5-9 ms wakeup hides completely behind the drafter pass.
        m.wakeEngramNvme();
        if (m.prof) m.t_absorb = m.now() - t1;
    }

    /// The scheduler's cost profile (lane admission and draft depth): the measured one when TF_DS_ROUND_MS /
    /// TF_DS_DRAFT_MS give it, else GB10's reference.
    pub fn costs(m: *const Model) draft.scheduler_costs.Profile {
        return .{ .round_ms = m.round_ms, .draft_ms = m.draft_ms };
    }

    /// The rounds' GPU clocks (a profile): the forward's start and each stretch's ends, for its gaps.
    pub fn useClock(m: *Model, marks: u8) !void {
        m.rd.clk_marks = marks == 1 or marks == 3;
        m.rd.clk_ratio = if (marks == 3) 2 else null;
        m.rd.clk_layers = marks == 2 or marks == 3;
        if (m.rd.clk == 0) m.rd.clk = try m.arena.take((1 + 2 * round.Round.max_clocks) * 8);
    }

    /// The rounds' GPU time by phase (eager rounds; --profile 2): a timer on the round.
    pub fn usePhaseTimer(m: *Model) !void {
        if (!m.phase_timer) return error.PhaseTimerNotInHandshake; // (Options.phase_timer at open)
        if (m.timer != null) return;
        const t = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(t);
        t.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.timer = t;
        const pt = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(pt);
        pt.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.ptimer = pt;
        m.rd.timer = t;
    }

    /// The monotonic clock (ns).
    pub fn now(m: *const Model) u64 {
        return @intCast(std.Io.Timestamp.now(m.io, .awake).nanoseconds);
    }

    /// The round's logits, R rows of the vocabulary, on the host (after verify).
    /// The round's greedy tokens from `.argmax` head mode: zero extra GPU launch, zero 2nd stream sync, 32..512 B D2H.
    pub fn roundArgmaxMeta(m: *Model, R: usize) ![]const u32 {
        const d = m.ctx.d;
        const n_u32 = m.eng.world * R * 4;
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.head_meta_host[0..n_u32]), m.rd.head_meta);
        for (0..R) |r| m.amax_host[r] = @import("sampling.zig").mergeArgmaxMeta(m.head_meta_host[0..n_u32], m.eng.world, R, r);
        return m.amax_host[0..R];
    }

    /// The round's gathered per-rank Top-64 metadata from `.topk64` head mode: zero 2nd sync, 1..16 KiB D2H.
    pub fn roundTopk64Meta(m: *Model, R: usize) ![]const u32 {
        const d = m.ctx.d;
        const n_u32 = m.eng.world * R * 128;
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.head_meta_host[0..n_u32]), m.rd.head_meta);
        return m.head_meta_host[0..n_u32];
    }

    /// The round's greedy tokens, R rows (the device's argmax of the round's logits, as sampling.argmax), on the host.
    pub fn roundArgmax(m: *Model, R: usize) ![]const u32 {
        const d = m.ctx.d;
        try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax);
        try m.stream.synchronize();
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.amax_host[0..R]), m.amax);
        return m.amax_host[0..R];
    }

    pub fn roundLogits(m: *Model, R: usize) ![]const f32 {
        const d = m.ctx.d;
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[0 .. R * m.vocab]), m.rd.logits);
        return m.logits[0 .. R * m.vocab];
    }

    /// Row `r` of the round's logits on the host (after verify): a constrained greedy row whose argmax its grammar refused.
    pub fn roundLogitsRow(m: *Model, r: usize) ![]const f32 {
        const d = m.ctx.d;
        const V = m.vocab;
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[r * V ..][0..V]), m.rd.logits + r * V * @sizeOf(f32));
        return m.logits[r * V ..][0..V];
    }

    /// The prompt's logits on the host (after a fill's last chunk).
    pub fn promptLogitsHost(m: *Model) ![]const f32 {
        const d = m.ctx.d;
        try m.stream.synchronize();
        try m.coll.check();
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[0..m.vocab]), m.ch.head_g);
        return m.logits[0..m.vocab];
    }

    /// Whether a pass may carry the streams' sampling keys (draft.Drafter.races); both ranks run one kit.
    pub fn draftRaces(m: *const Model) bool {
        return if (m.dr) |*dr| dr.races(&m.eng) else false;
    }

    /// The drafter's batched pass for N streams: each one's pending token at position q0 in its slot (its rings hold
    /// its positions below q0), `steps` drafts each on the host; `keys` (draftRaces()) draw each stream's drafts.
    pub fn pass(m: *Model, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, keys: ?[]const draft.SampleKey) !void {
        if (m.dr == null) return error.NoDrafter;
        const dr = &m.dr.?;
        const pool = &m.dpool.?;
        for (q0, slots) |q, s| pool.absorbed[@intCast(s)] = @intCast(q);
        try dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, keys, null);
        try m.coll.check(); // (the pass read its drafts back: the stream is synchronized)
    }
};

test "a split keeps the first half encoder-only and both halves within their chunks" {
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2048, 2048, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2048, 1920, 1024, 1024)); // the prompt's last chunk
    try std.testing.expectEqual(@as(?usize, 1004), Model.splitAt(2010, 1882, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2047, 1919, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 384), Model.splitAt(800, 2048, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 72), Model.splitAt(200, 72, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, null), Model.splitAt(2048, 900, 1024, 1024)); // the second half cannot fit
}

test "a launch identity is one plan token of at most 16 characters" {
    try std.testing.expectEqualStrings("-", Model.launchWord(null));
    try std.testing.expectEqualStrings("-", Model.launchWord(""));
    try std.testing.expectEqualStrings("dcaaee0c2178", Model.launchWord("dcaaee0c2178"));
    try std.testing.expectEqualStrings("243b984d1069b190", Model.launchWord("243b984d1069b190e762b3f9eaf12c90"));
    try std.testing.expectEqualStrings("abc", Model.launchWord("abc def"));
}

test "the handshake names what orders a prompt chunk's gathers: split, zip, chunk rows, phase timer, frames" {
    var b: [128]u8 = undefined;
    const frames = std.fmt.comptimePrint("{d}", .{frame_protocol});
    try std.testing.expectEqualStrings("prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++ frames, try Model.gatherOrder(&b, 256, true, false));
    try std.testing.expectEqualStrings("prefill_split=0 prefill_zip=true chunk_caps=2048/0 phase_timer=true frames=" ++ frames, try Model.gatherOrder(&b, 0, true, true));
    try std.testing.expectEqualStrings("prefill_split=256 prefill_zip=true chunk_caps=2048/2048 phase_timer=false frames=" ++ frames, try Model.gatherOrderFor(&b, 256, true, false, 4096));
    try std.testing.expectEqualStrings("prefill_split=256 prefill_zip=true chunk_caps=4096/4096 phase_timer=false frames=" ++ frames, try Model.gatherOrderFor(&b, 256, true, false, 8192));
    try std.testing.expectEqual([2]usize{ 4096, 4096 }, chunkCapsFor(256, 8192));
    try std.testing.expectEqual([2]usize{ 2048, 2048 }, chunkCapsFor(256, 4096));
    try std.testing.expectEqual([2]usize{ 1024, 1024 }, chunkCapsFor(256, 2048));
    try std.testing.expectEqual(@as(?usize, 4096), Model.splitAt(8192, 8064, 4096, 4096));
    try std.testing.expectEqual(@as(?usize, 3072), Model.splitAt(6144, 8064, 4096, 4096));
}

test "the handshake's plan text is the stock one with sf-disk off, and says disk=1, edit= and image_tokens= only when set" {
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    // the stock format, byte for byte (frames= is the protocol number: the disk frames do not change it)
    const stock = "drafts=true engram=true graphs=false pool=8192 streams=1 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=true";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = false, .pool = 8192, .streams = 1, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = true, .disk = false };
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.disk = true;
    try std.testing.expectEqualStrings(stock ++ " disk=1", try Model.planText(&buf, p));
    // a context at the pool is the stock layout; below it, the ranks compare it
    p.disk = false;
    p.context = 8192;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.context = 4096;
    const split = try Model.planText(&buf, p);
    try std.testing.expect(std.mem.indexOf(u8, split, "pool=8192 context=4096 streams=1 ") != null);
    // a weight override names its rank-neutral id after disk=1, so peers and sf-disk isolate it from stock
    p.context = 0;
    p.disk = true;
    p.override = "unbound-v2";
    try std.testing.expectEqualStrings(stock ++ " disk=1 override=unbound-v2", try Model.planText(&buf, p));
    // a cap other than the default comes last, so peers that reserved different image rows refuse each other at start
    p.image_rows = image_rows_default;
    try std.testing.expectEqualStrings(stock ++ " disk=1 override=unbound-v2", try Model.planText(&buf, p));
    p.image_rows = 32768;
    try std.testing.expectEqualStrings(stock ++ " disk=1 override=unbound-v2 image_tokens=32768", try Model.planText(&buf, p));
    p.disk = false;
    p.override = "";
    try std.testing.expectEqualStrings(stock ++ " image_tokens=32768", try Model.planText(&buf, p));
    try std.testing.expect(!@hasField(Options, "disk") or (Options{ .model_dir = "", .cache_dir = "", .kit_dir = "", .rank = 0, .world = 2, .master = .{ 0, 0, 0, 0 }, .port = 0 }).disk == false);
}

test "TF_DS_HC_INLINE is resolved before any Round: off keeps the stock plan and namespace, on changes both" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = env.unsetenv(tri_hc.inline_env);
    defer tri_hc.inline_mix = false;
    const di = @import("disk_identity.zig");
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    const stock = "drafts=true engram=true graphs=true pool=8192 streams=4 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=false disk=1";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 8192, .streams = 4, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = false, .disk = true };
    // what Model.open does before identity (no Round), then the plan text identity builds from that same variable
    var ob: [512]u8 = undefined;
    var nb: [512]u8 = undefined;
    _ = env.unsetenv(tri_hc.inline_env);
    tri_hc.inline_mix = true; // (a stale value: the resolution overwrites it)
    try std.testing.expect(!try Model.resolveHcInline());
    try std.testing.expect(!tri_hc.inline_mix);
    p.hc_inline = tri_hc.inline_mix;
    const off = try Model.planText(&ob, p);
    try std.testing.expectEqualStrings(stock, off); // off: today's text, byte for byte
    _ = env.setenv(tri_hc.inline_env, "0", 1);
    try std.testing.expect(!try Model.resolveHcInline());
    _ = env.setenv(tri_hc.inline_env, "1", 1);
    try std.testing.expect(try Model.resolveHcInline());
    try std.testing.expect(tri_hc.inline_mix);
    p.hc_inline = tri_hc.inline_mix;
    const on = try Model.planText(&nb, p);
    try std.testing.expectEqualStrings(stock ++ " hc_inline=1", on);
    // a value other than 0 or 1 is refused, and leaves the variable as it was
    _ = env.setenv(tri_hc.inline_env, "yes", 1);
    try std.testing.expectError(error.BadSetting, Model.resolveHcInline());
    _ = env.setenv(tri_hc.inline_env, "", 1);
    try std.testing.expectError(error.BadSetting, Model.resolveHcInline());
    try std.testing.expect(tri_hc.inline_mix);
    // sf-disk's namespace and chain seed (conf= dropped from both): the two settings never share a directory or a chain
    const a = std.testing.allocator;
    var parts: di.Parts = .{ .rank = 0, .world = 2, .deploy = "70cfb8c", .bundle = "c178a012", .kit_sha256 = "k", .hip_runtime = 1, .arch = "gfx1151", .plan = off, .engram = "none", .token_map = "none", .ds_kit = "d", .window = 128, .snap_bytes = 1, .planes = "" };
    const id_off = try di.identityText(a, parts);
    defer a.free(id_off);
    const seed_off = try di.seedText(a, parts);
    defer a.free(seed_off);
    try std.testing.expect(std.mem.indexOf(u8, id_off, "hc_inline") == null);
    parts.plan = on;
    const id_on = try di.identityText(a, parts);
    defer a.free(id_on);
    const seed_on = try di.seedText(a, parts);
    defer a.free(seed_on);
    try std.testing.expect(!std.mem.eql(u8, id_off, id_on));
    try std.testing.expect(!std.mem.eql(u8, seed_off, seed_on));
    try std.testing.expect(std.mem.indexOf(u8, id_on, "\nplan.hc_inline=1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, seed_on, "\nplan.hc_inline=1\n") != null);
    // the namespace's directory name (pd.namespaceOf) differs too
    const pd = @import("core").prompt_disk;
    try std.testing.expect(!std.mem.eql(u8, &pd.namespaceOf(id_off), &pd.namespaceOf(id_on)));
}

/// Linux /proc/meminfo MemAvailable and CmaFree in bytes (shared core/meminfo.zig helper).
fn hostMemInfo(io: std.Io) ?@import("core").meminfo.MemInfo {
    return @import("core").meminfo.read(io);
}
