//! w-tri's HIP kernels in place of Triton launches and hipBLAS GEMMs (HIP builds; TF_DS_AUX, default hip):
//!   aux.sparse_attn  for _sparse_attn_part: split partials (the Triton merge kernels unchanged) or one pass
//!   aux.index_rows   for the indexer's scores without a base or candidates (_index_score_rows; _index_score of a
//!                    prompt chunk of at most 16 rows)
//!   aux.hc_mix_pf    for _hc_mix_pf at every row count (a token's bits never depend on the chunk it landed in:
//!                    chunked prefill and kept prefixes; Triton's lead at 32-128 rows is at most 38 us a call)
//!   aux.gate_logits  (gate) for a prompt chunk's router gate past decode_rows rows: x bf16 . gate_w fp16^T into fp32
//!                    logits from the weight as stored, in place of toF32 + f16ToF32 + the hipBLAS sgemm (within
//!                    gamma(5120) of fp64, as the sgemm)
//!   aux.gate_logits  (idxw, its ne = 32 build) for the indexer's head weights past decode_rows rows: x . weights_proj^T
//!                    from the fp16 weight, in place of toF32 + the hipBLAS sgemm on the fp32 copy
//!   aux.rope_heads   (rope) for _rope_heads at every row count: _rope_heads' bits
//! A shape a kernel does not take keeps its Triton launch or GEMM (tri_attn.sparseAttn, tri_index.indexScore,
//! tri_hc.hcMixPf, tri_norm.gateLogits, tri_norm.ropeHeads ask first). The by-value arguments are abi.h's structs
//! (hip_load.zig checks the layouts). CUDA builds never set Tri.aux.
const std = @import("std");
const gpu = @import("gpu");

/// tf_ds_aux_attn_args. flags: 1 ring, 2 compressed keys, 4 packed FP4, 8 one pass, 16 per-row bases.
pub const AttnArgs = extern struct {
    q: u64,
    wsrc: u64,
    wlo: u64,
    comp: u64,
    csc: u64,
    idx: u64,
    pos: u64,
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    out: u64,
    rbase: u64,
    cbase: u64,
    ring_size: i32,
    n_idx: i32,
    rows: i32,
    heads: i32,
    win: i32,
    splits: i32,
    flags: i32,
    pad0: i32 = 0,
    scale: f32,
    pad1: i32 = 0,
};

/// tf_ds_aux_attn_rot1024_args: Pack D1 fused one-pass prefill sparse attention + inv-RoPE + FITQ rot_in=1024 A8 quant.
pub const AttnRot1024Args = extern struct {
    q: u64,
    wsrc: u64,
    wlo: u64,
    comp: u64,
    csc: u64,
    idx: u64,
    pos: u64,
    sink: u64,
    rbase: u64,
    cbase: u64,
    cos_t: u64,
    sin_t: u64,
    sign_in: u64,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    ring_size: i32,
    n_idx: i32,
    rows: i32,
    heads: i32,
    win: i32,
    rd: i32,
    flags: i32,
    pad0: i32 = 0,
    scale: f32,
    pad1: i32 = 0,
};

/// tf_ds_aux_attn_merge_args: native HIP sparse attention split-merge (replaces Triton _sparse_attn_merge).
pub const AttnMergeArgs = extern struct {
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    out: u64,
    rows: i32,
    heads: i32,
    hd: i32,
    splits: i32,
};

/// tf_ds_aux_index_args. flags: 1 int64 keys, 2 (with keys) tile maxima into tmax, 4 fused candidate pool mask skip.
pub const IndexArgs = extern struct {
    q: u64,
    k: u64,
    ks: u64,
    w: u64,
    vis: u64,
    out: u64,
    tmax: u64,
    pool: u64 = 0,
    rows: i32,
    n: i32,
    nt: i32,
    flags: i32,
    pool_ms: i32 = 0,
    cb: i32 = 8,
};

/// tf_ds_aux_index_dec_args. flags: 1 keys, 2 tmax, 4 has_base, 8 has_cand, 16 dead_pad, 32 cand_blocks.
pub const IndexDecArgs = extern struct {
    q: u64,
    k: u64,
    ks: u64,
    w: u64,
    vis: u64,
    kb: u64,
    cand: u64,
    out: u64,
    tmax: u64,
    rows: i32,
    n: i32,
    nout: i32,
    nt: i32,
    cs: i32,
    cb: i32,
    flags: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_topk_pruned_args: single-kernel fused pruned top-k selection (BN=64, 1 <= k <= 512, arbitrary nt >= k).
pub const TopkPrunedArgs = extern struct {
    keys: u64,
    tmax: u64,
    vis: u64,
    out: u64,
    ks: i64,
    rows: i32,
    n: i32,
    nt: i32,
    k: i32,
};

/// tf_ds_aux_topk_sel_args: native HIP topk_sel, topk_finish, and gather_tiles args.
pub const TopkSelArgs = extern struct {
    keys: u64,
    vis: u64,
    out: u64,
    ks: i64,
    rows: i32,
    n: i32,
    k: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_score_keys_args: native HIP score_keys (replaces Triton _score_keys, flags bit 0 = has_tmax).
pub const ScoreKeysArgs = extern struct {
    score: u64,
    out: u64,
    tmax: u64,
    rows: i32,
    n: i32,
    nt: i32,
    flags: i32,
};

/// tf_ds_aux_index_approx_args: 2-stage IU4 coarse-to-fine indexer kernels.
pub const IndexApproxArgs = extern struct {
    q: u64,
    k: u64,
    ks: u64,
    w: u64,
    vis: u64,
    out: u64,
    aux0: u64,
    aux1: u64,
    rows: i32,
    n_in: i32,
    n_p: i32,
    nt_p: i32,
    n_blks: i32,
    pool_b: i32,
};

/// tf_ds_aux_hc_mix_args. flags: 1 posted (xo written from x, the gathered g, post and comb).
pub const HcMixArgs = extern struct { x: u64, xo: u64, g: u64, post: u64, comb: u64, @"fn": u64, part: u64, rs: i64, rows: i32, world: i32, flags: i32, pad0: i32 = 0 };

/// tf_ds_aux_hc_mix_c_args: Pack D2 mHC mix + fused pre-collapsed c_out (bf16 [rows, 5120] = sum_s pre_in[s]*xo[s]).
pub const HcMixCArgs = extern struct { x: u64, xo: u64, g: u64, post: u64, comb: u64, @"fn": u64, part: u64, pre_in: u64, c_out: u64, rs: i64, rows: i32, world: i32, flags: i32, pad0: i32 = 0 };

/// tf_ds_aux_hc_finish_args: single-pass non-temporal mHC collapse + RMSNorm + Sinkhorn for prefill chunks.
pub const HcFinishArgs = extern struct {
    x: u64,
    part: u64,
    base: u64,
    scale: u64,
    pre_in: u64,
    nw: u64,
    out: u64,
    pre_out: u64,
    post: u64,
    comb: u64,
    eps: f32,
    hc_eps: f32,
    rows: i32,
    iters: i32,
    flags: i32 = 0,
    pad0: i32 = 0,
};

/// tf_ds_aux_hc_finish_rot_args: Stage 5 fused hc_finish_c + Block-128 rotated A8 quant (MoE q1 or dual plain8 attn q2).
pub const HcFinishRotArgs = extern struct {
    base: HcFinishArgs,
    sign_in1: u64,
    act_i8_1: u64,
    act_scale_1: u64,
    act_sum_1: u64 = 0,
    sign_in2: u64 = 0,
    act_i8_2: u64 = 0,
    act_scale_2: u64 = 0,
    rot_flags: u32 = 0,
    rot_pad0: u32 = 0,
};

/// tf_ds_aux_engram_gate_args: single-pass mHC Engram gate (reads V once/row, H once/stream).
pub const EngramGateArgs = extern struct {
    h: u64,
    kv: u64,
    qk: u64,
    out: u64,
    eps: f32,
    rows: i32,
};

/// tf_ds_aux_hc_post_args: native HIP mHC post (replaces Triton _hc_post & _hc_post_only).
pub const HcPostArgs = extern struct {
    g: u64,
    x: u64,
    xo: u64,
    post: u64,
    comb: u64,
    rs: i64,
    rows: i32,
    d: i32,
    world: i32,
    flags: i32 = 0,
};

/// tf_ds_aux_hc_collapse_args: native HIP mHC collapse / tap (replaces Triton _collapse & _tap).
pub const HcCollapseArgs = extern struct {
    x: u64,
    pre: u64,
    out: u64,
    os: i64,
    rows: i32,
    d: i32,
};

/// tf_ds_aux_embed_init_args: native HIP BF16 embed_init (replaces Triton _embed_init).
pub const EmbedInitArgs = extern struct {
    emb: u64,
    ids: u64,
    h: u64,
    pre: u64,
    rows: i32,
    d: i32,
    hc: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_tri_rmsnorm_args: native HIP row RMSNorm (replaces Triton _rmsnorm).
pub const TriRmsnormArgs = extern struct {
    x: u64,
    w: u64,
    out: u64,
    xs: i64,
    os: i64,
    eps: f32,
    rows: i32,
    d: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_gather_compress2_rmsnorm_args: Wave 4B fused Ratio-2 KV gather + compress2 + tri_rmsnorm.
pub const GatherCompress2RmsnormArgs = extern struct {
    raw_kv: u64,
    raw_score: u64,
    gi: u64,
    w: u64,
    out: u64,
    invalid: u64,
    n_raw: u64,
    eps: f32,
    rows: i32,
    d: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_route_args: 8-wave MoE top-k router (kc > 0: chunk partials S[R, kc, ne]; kc == 0: logits L[R, ne]).
/// `topp`: 0.0 = exact full top-k (0-bit identical); (0, 1) = cumulative-weight top-p expert pruning.
pub const RouteArgs = extern struct {
    src: u64,
    bias: u64,
    pick: u64,
    wts: u64,
    scale: f32,
    shared_id: i32,
    ne: i32,
    topk: i32,
    slots: i32,
    kc: i32,
    rows: i32,
    topp: f32 = 0.0,
};

/// tf_ds_aux_rowmm_parts_args: MoE decode router partial matmul S[R, kc, N] (kc = K / 256), 0-bit exact to _rowmm_parts.
pub const RowmmPartsArgs = extern struct {
    x: u64,
    w: u64,
    s: u64,
    xs: i32,
    rows: i32,
    k: i32,
    n: i32,
    kc: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_rowmm2_args: native HIP rowmm2 / rowmm_wts (replaces Triton _rowmm2 & _rowmm2r, 0-ULP exact).
pub const Rowmm2Args = extern struct {
    x: u64,
    w: u64,
    out: u64,
    xs: i32,
    rows: i32,
    k: i32,
    n: i32,
    scale: f32,
    flags: i32,
};

/// tf_ds_aux_gate_args: out fp32 [rows, ne] = x bf16 [rows, 5120] . w fp16 [ne, 5120]^T (or bf16 scaled when flags bit 0).
pub const GateArgs = extern struct { x: u64, w: u64, out: u64, rows: i32, ne: i32, flags: i32 = 0, scale: f32 = 1.0 };

/// tf_ds_aux_rope_heads_args: x bf16 [rows, h, hd] rotated in place on its last rd dims. flags: 1 inverse.
pub const RopeHeadsArgs = extern struct { x: u64, cos: u64, sin: u64, pos: u64, rows: i32, h: i32, hd: i32, rd: i32, flags: i32, pad0: i32 = 0 };

/// tf_ds_aux_kv_norm_rope_args: fused window KV RMSNorm + RoPE + E4M3 quant-dequant + ring scatter (D = 512).
pub const KvNormRopeArgs = extern struct {
    y: u64,
    w: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    out: u64,
    ring: u64,
    slot_of: u64,
    eps: f32,
    rows: i32,
    d: i32,
    rd: i32,
    flags: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_rmsnorm_rope_fp4_store_args: fused optional RMSNorm + RoPE + packed FP4 store (D in {128, 512}).
pub const RmsnormRopeFp4StoreArgs = extern struct {
    x: u64,
    w: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    codes: u64,
    scales: u64,
    dst_rows: u64,
    eps: f32,
    xs: i32,
    rows: i32,
    d: i32,
    rd: i32,
    block: i32,
    flags: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_rope_fp4qd_p2_args: fused indexer query RoPE + FP4 pow2 quant-dequant (hd = 128, block = 32).
pub const RopeFp4QdP2Args = extern struct {
    x: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    out: u64,
    rows: i32,
    h: i32,
    hd: i32,
    rd: i32,
    flags: i32 = 0,
    pad0: i32 = 0,
};

/// tf_ds_markov_key: a row's sampling seed, its first draft's position and 1 / its draft temperature (0: greedy).
pub const MarkovKey = extern struct { seed: u64 = 0, position: u64 = 0, inv_t: f32 = 0, pad0: u32 = 0 };

/// tf_ds_aux_markov_race_args: each row's best (value, token, 0, 0) of score * inv_t + its Gumbel draw into send.
pub const MarkovRaceArgs = extern struct { lg: u64, tok: u64, slot: u64, cache: u64, stage: u64, keys: u64, send: u64, l_row: i64, t_stride: i64, c_row: i64, s_row: i64, n_rows: i32, n_cols: i32, id0: i32, step: i32 };

/// tf_ds_aux_markov_bias_args: DSpark Markov bias rows for missed tokens (0-spill FP16 WMMA replacing Triton _bias).
pub const MarkovBiasArgs = extern struct { tok: u64, slot: u64, emb: u64, head: u64, out: u64, t_stride: i64, o_row: i64, n_rows: i32, n_cols: i32, seg0: i32, rank: i32 };

/// tf_ds_aux_markov_pack_i8_args: startup FP16 -> per-row symmetric INT8 quantizer for this rank's markov_head slice.
pub const MarkovPackI8Args = extern struct { head_f16: u64, head_i8: u64, head_scale: u64, n_cols: i32, rank: i32 };

/// tf_ds_aux_markov_bias_i8_args: MALL-resident INT8 Markov bias rows for missed tokens (v_dot4_i32_i8, 0 spills).
pub const MarkovBiasI8Args = extern struct { tok: u64, slot: u64, emb: u64, head_i8: u64, head_scale: u64, out: u64, t_stride: i64, o_row: i64, n_rows: i32, n_cols: i32, seg0: i32, rank: i32 };

/// tf_ds_aux_markov_fused_i8_args: 40-CU fused INT8 Markov bias + greedy/sampled tiled argmax (0-bit exact).
pub const MarkovFusedI8Args = extern struct {
    lg: u64,
    tok: u64,
    slot: u64,
    cache: u64,
    emb: u64,
    head_i8: u64,
    head_scale: u64,
    keys: u64,
    pv: u64,
    pi: u64,
    l_row: i64,
    t_stride: i64,
    c_row: i64,
    n_rows: i32,
    n_cols: i32,
    id0: i32,
    step: i32,
    n_part: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_markov_score_args: native HIP Markov greedy scoring (replaces Triton _score).
pub const MarkovScoreArgs = extern struct {
    lg: u64,
    tok: u64,
    slot: u64,
    cache: u64,
    stage: u64,
    pv: u64,
    pi: u64,
    l_seg: i64,
    l_row: i64,
    t_stride: i64,
    c_row: i64,
    s_row: i64,
    n_rows: i32,
    n_cols: i32,
    seg0: i32,
    n_part: i32,
};

/// tf_ds_aux_markov_finish_args: native HIP Markov step finish (replaces Triton _finish).
pub const MarkovFinishArgs = extern struct {
    pv: u64,
    pi: u64,
    out: u64,
    send_buf: u64,
    o_stride: i64,
    n_rows: i32,
    n_part: i32,
    do_send: i32,
    pad0: i32 = 0,
};

/// tf_ds_aux_markov_pick_args: native HIP Markov multi-rank pick (replaces Triton _pick).
pub const MarkovPickArgs = extern struct {
    g: u64,
    out: u64,
    o_stride: i64,
    n_rows: i32,
    world: i32,
};

/// aux.markov_race's block: a row a workgroup.
pub const markov_race_block = 1024;
/// aux.markov_bias's block and compiled rank: 8 waves covering 256 columns per WG, rank 256.
pub const markov_bias_block = 256;
pub const markov_bias_rank = 256;
pub const markov_pack_i8_block = 256;
pub const markov_bias_i8_block = 256;
pub const markov_bias_i8_cols = 64;
pub const markov_fused_i8_block = 256;
pub const markov_score_block = 256;
pub const markov_finish_block = 128;
pub const markov_pick_block = 32;
pub const attn_merge_block = 128;
pub const topk_sel_block = 512;
pub const gather_tiles_block = 64;
pub const score_keys_block = 256;
pub const rowmm2_block = 640;

/// The kernels' compiled shapes (registry.json's specs) and limits.
pub const attn_heads = 32;
pub const attn_hd = 512;
pub const attn_window = 128;
/// aux.sparse_attn reads at most this many picks a row (it clamps, so a longer list keeps the Triton launch).
pub const attn_max_idx = 512;
pub const index_heads = 32;
pub const index_dim = 128;
/// aux.index_rows: rows a workgroup, base WG target (240) for small-nt saturation, and wide WG target (600)
/// whenever each split still holds >= 32 key tiles (2048 keys), selecting splits to maximize 60-WG wave occupancy.
pub const index_rows_wg = 8;
pub const index_target_wgs = 240;
pub const index_wide_target_wgs = 600;
pub const index_wide_min_tiles = 32;
/// aux.topk_pruned_f32: fused Stage-1 tmax top-k + Stage-2 coalesced BN=64 f32 gather/select + bitonic sort + vis mask.
pub const topk_pruned_bn = 64;
pub const topk_pruned_max_k = 512;
pub const topk_pruned_block = 1024;
pub const hc_d = 5120;
pub const hc_nb = 40;
/// aux.hc_mix_pf: rows a workgroup, and the column blocks of a row group.
pub const hc_rows_wg = 32;
pub const hc_cols = 10;
/// aux.hc_mix_dec (decode mHC mix, rows 1..80 in 4-row tiles), aux.hc_finish (single-pass prefill mHC finish), and aux.engram_gate.
pub const hc_dec_max_rows = 80;
pub const hc_dec_rpw = 4;
pub const hc_dec_block = 256;
pub fn hcDecGrid(rows: usize) [3]u32 {
    return .{ hc_nb, @intCast((rows + hc_dec_rpw - 1) / hc_dec_rpw), 1 };
}
pub const hc_finish_block = 320;
pub const hc_finish_dec_block = 640;
pub const hc_sinkhorn_block = 32;
pub const hc_vec_block = 128;
pub const tri_rmsnorm_block = 256;
pub const engram_gate_block = 320;
/// aux.route (8-wave MoE router, ne <= 512, topk <= 16, slots <= 32).
pub const route_max_ne = 512;
pub const route_max_topk = 16;
pub const route_max_slots = 32;
pub const route_block = 256;
/// aux.rowmm_parts: decode/draft router partial matmul (rows 1..24, EWG=32, block 64 for N>128 / block 128 for N<=128).
pub const rowmm_max_rows = 24;
pub const rowmm_ewg = 32;
pub const rowmm_epw_w2 = 16;
pub const rowmm_epw_w4 = 8;
pub const rowmm_block_w2 = 64;
pub const rowmm_block_w4 = 128;
/// aux.gate_logits: the row width both builds are compiled for; the router build's experts a workgroup (ne a multiple
/// of it) and rows a workgroup; the indexer build's ne, rows a workgroup and block.
pub const gate_d = 5120;
pub const gate_bn = 64;
pub const gate_rows_wg = 128;
pub const gate32_ne = 32;
pub const gate32_rows_wg = 32;
pub const gate32_block = 128;
/// aux.rope_heads: pairs a thread (rd a multiple of 2 x this; 16-byte loads of x, cos and sin).
pub const rope_pairs = 4;
/// Fused RoPE + quant/store native HIP kernels (aux_rope.hip).
pub const kv_norm_rope_d = 512;
pub const kv_norm_rope_block = 128;
pub const rope_fp4qd_hd = 128;

/// Which of them take their HIP kernel (the field names are TF_DS_AUX's list items).
pub const Which = struct {
    attn: bool = true,
    index: bool = true,
    hc: bool = true,
    gate: bool = true,
    idxw: bool = true,
    rope: bool = true,

    pub const triton: Which = .{ .attn = false, .index = false, .hc = false, .gate = false, .idxw = false, .rope = false };

    /// TF_DS_AUX's value: hip (all), triton (none), or a comma list of attn, index, hc, gate, idxw, rope (those on HIP).
    pub fn parse(spec: []const u8) error{BadSetting}!Which {
        if (std.mem.eql(u8, spec, "hip")) return .{};
        if (std.mem.eql(u8, spec, "triton")) return triton;
        var w = triton;
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |item| {
            var known = false;
            inline for (@typeInfo(Which).@"struct".field_names) |f| if (std.mem.eql(u8, item, f)) {
                @field(w, f) = true;
                known = true;
            };
            if (!known) return error.BadSetting;
        }
        return w;
    }

    /// TF_DS_AUX from the environment (unset: hip).
    pub fn fromEnv() error{BadSetting}!Which {
        const v = std.c.getenv("TF_DS_AUX") orelse return .{};
        return parse(std.mem.span(v));
    }

    /// The selection as the handshake's plan and the logs name it: hip, triton, or the HIP ones listed (buf: 32 bytes).
    pub fn name(w: Which, buf: []u8) []const u8 {
        if (std.meta.eql(w, Which{})) return "hip";
        if (std.meta.eql(w, triton)) return "triton";
        var n: usize = 0;
        inline for (@typeInfo(Which).@"struct".field_names) |f| if (@field(w, f)) {
            if (n > 0) {
                buf[n] = ',';
                n += 1;
            }
            @memcpy(buf[n..][0..f.len], f);
            n += f.len;
        };
        return buf[0..n];
    }
};

/// The bound kernels (null: that launch stays Triton, or the GEMM hipBLAS).
pub const Aux = struct {
    attn: ?gpu.Function = null,
    attn_rot_b128: ?gpu.Function = null,
    attn_merge: ?gpu.Function = null,
    index: ?gpu.Function = null,
    index_kt: ?gpu.Function = null,
    index_st: ?gpu.Function = null,
    index_pooled: ?gpu.Function = null,
    index_dec: ?gpu.Function = null,
    index_pack_k_i4: ?gpu.Function = null,
    index_pack_q_i4: ?gpu.Function = null,
    index_s1_iu4: ?gpu.Function = null,
    index_s2_finish: ?gpu.Function = null,
    topk_pruned_f32: ?gpu.Function = null,
    topk_sel: ?gpu.Function = null,
    topk_finish: ?gpu.Function = null,
    gather_tiles: ?gpu.Function = null,
    score_keys: ?gpu.Function = null,
    hc_mix_c: ?gpu.Function = null,
    hc_mix_dec: ?gpu.Function = null,
    hc_finish_c: ?gpu.Function = null,
    hc_finish_c_rot_q1: ?gpu.Function = null,
    hc_finish_c_rot_q2: ?gpu.Function = null,
    hc_finish_dec: ?gpu.Function = null,
    hc_finish_dec_rot_q1: ?gpu.Function = null,
    hc_finish_dec_rot_q2: ?gpu.Function = null,
    hc_sinkhorn: ?gpu.Function = null,
    hc_post: ?gpu.Function = null,
    hc_collapse: ?gpu.Function = null,
    hc_tap: ?gpu.Function = null,
    embed_init: ?gpu.Function = null,
    tri_rmsnorm: ?gpu.Function = null,
    gather_compress2_rmsnorm: ?gpu.Function = null,
    engram_gate: ?gpu.Function = null,
    gate: ?gpu.Function = null, // aux.gate_logits, ne a multiple of 64 (the router)
    gate32: ?gpu.Function = null, // aux.gate_logits, ne = 32 (the indexer's head weights)
    route: ?gpu.Function = null, // aux.route, ne <= 512 (replacing _route_parts and _route)
    rowmm_parts: ?gpu.Function = null, // aux.rowmm_parts, EWG=32, block 64 (epw=16, N > 128)
    rowmm_parts_small: ?gpu.Function = null, // aux.rowmm_parts, EWG=32, block 128 (epw=8, N <= 128)
    rowmm2: ?gpu.Function = null, // aux.rowmm2, replacing _rowmm2 & _rowmm2r
    rope: ?gpu.Function = null,
    kv_norm_rope: ?gpu.Function = null, // fused window KV RMSNorm + RoPE + E4M3 qd + ring scatter
    rmsnorm_rope_fp4_store: ?gpu.Function = null, // fused optional RMSNorm + RoPE + FP4 cache store
    rope_fp4qd_p2: ?gpu.Function = null, // fused indexer query RoPE + FP4 pow2 quant-dequant
    markov_race: ?gpu.Function = null, // the drafter's Markov step of a sampled pass (tri_markov.raceBest; no Triton form)
    markov_bias: ?gpu.Function = null, // DSpark Markov bias rows (0-spill FP16 WMMA replacing Triton _bias)
    markov_pack_i8: ?gpu.Function = null, // startup FP16 -> INT8 quantizer for markov_head slice
    markov_bias_i8: ?gpu.Function = null, // MALL-resident INT8 Markov bias rows (v_dot4_i32_i8)
    markov_fused_i8: ?gpu.Function = null, // 40-CU fused INT8 Markov bias + greedy/sampled tiled argmax
    markov_score: ?gpu.Function = null, // DSpark Markov greedy scoring (replacing Triton _score)
    markov_finish: ?gpu.Function = null, // DSpark Markov step finish (replacing Triton _finish)
    markov_pick: ?gpu.Function = null, // DSpark Markov multi-rank pick (replacing Triton _pick)
};

/// Shared wave-occupancy split chooser for `aux.index_rows*` and `aux.index_s1_iu4`.
fn bestSplitGrid(rows: usize, nt: usize, rows_wg: usize, lo_target: usize, hi_target: usize, min_tiles: usize, wave_wgs: usize) [3]u32 {
    const groups = (rows + rows_wg - 1) / rows_wg;
    const lo = @max(@as(usize, 1), @min(nt, lo_target / groups));
    const hi = @max(lo, @min(nt / min_tiles, hi_target / groups));
    var best_s = lo;
    var best_num: usize = 0;
    var best_den: usize = 1;
    var s = lo;
    while (s <= hi) : (s += 1) {
        const wgs = groups * s;
        const waves = (wgs + wave_wgs - 1) / wave_wgs;
        const den = waves * wave_wgs;
        if (wgs * 1000 * best_den > (best_num * 1000 + 5 * best_den) * den or
            (wgs * 1000 * best_den + 2 * best_den * den >= best_num * 1000 * den and wgs * 100 >= 96 * den and wgs > groups * best_s))
        {
            best_s = s;
            best_num = wgs;
            best_den = den;
        }
    }
    return .{ @intCast(groups), @intCast(best_s), 1 };
}

/// aux.index_rows' grid: groups of 8 rows by key-tile ranges (240 WGs baseline; up to 600 WGs when each split
/// still holds >= 32 tiles, choosing splits that maximize 60-WG full-wave occupancy on gfx1151).
pub fn indexGrid(rows: usize, nt: usize) [3]u32 {
    return bestSplitGrid(rows, nt, index_rows_wg, index_target_wgs, index_wide_target_wgs, index_wide_min_tiles, 60);
}

/// aux.index_dec's grid: 1 row a workgroup by key-tile ranges, about 240 workgroups in all.
pub fn indexDecGrid(rows: usize, nt: usize) [3]u32 {
    const splits = @max(1, @min(nt, index_target_wgs / @max(rows, 1)));
    return .{ @intCast(rows), @intCast(splits), 1 };
}

/// aux.index_s1_iu4's grid: RT=16 (512T = 16 waves/WG, 2 WGs/WGP = 40 WGs/wave on gfx1151).
pub fn indexApproxS1Grid(rows: usize, nt: usize) [3]u32 {
    return bestSplitGrid(rows, nt, 16, 160, 400, 32, 40);
}

/// aux.topk_pruned_f32's grid: 1 row per 1024-thread workgroup.
pub fn topkPrunedGrid(rows: usize) [3]u32 {
    return .{ @intCast(rows), 1, 1 };
}

/// aux.rowmm_parts' grid: K-chunks along x (sequential DRAM row hits across W[e, :]), expert groups of 32 along y.
pub fn rowmmPartsGrid(kc: usize, n: usize) [3]u32 {
    return .{ @intCast(kc), @intCast((n + rowmm_ewg - 1) / rowmm_ewg), 1 };
}

/// aux.hc_mix_pf's grid: 10 column blocks a group of 32 rows.
pub fn hcGrid(rows: usize) [3]u32 {
    return .{ @intCast(hc_cols * ((rows + hc_rows_wg - 1) / hc_rows_wg)), 1, 1 };
}

/// aux.gate_logits' grid: the router build's 128 rows by 64 experts a workgroup, or the indexer build's 32 rows.
pub fn gateGrid(rows: usize, ne: usize) [3]u32 {
    if (ne == gate32_ne) return .{ @intCast((rows + gate32_rows_wg - 1) / gate32_rows_wg), 1, 1 };
    return .{ @intCast((rows + gate_rows_wg - 1) / gate_rows_wg), @intCast(ne / gate_bn), 1 };
}

/// aux.rope_heads' grid: a thread four pairs of a row's head, 256 threads a workgroup.
pub fn ropeGrid(rows: usize, h: usize, rd: usize) [3]u32 {
    return .{ @intCast((rows * h * (rd / (2 * rope_pairs)) + 255) / 256), 1, 1 };
}

/// aux.rmsnorm_rope_fp4_store's grid: 4 rows/WG for d = 128, 1 row/WG for d = 512.
pub fn rmsnormRopeFp4StoreGrid(rows: usize, d: usize) [3]u32 {
    const rows_wg: usize = if (d == 128) 4 else 1;
    return .{ @intCast((rows + rows_wg - 1) / rows_wg), 1, 1 };
}

/// aux.rope_fp4qd_p2's grid: 4 heads per 256-thread WG (hd = 128).
pub fn ropeFp4QdP2Grid(rows: usize, h: usize) [3]u32 {
    return .{ @intCast((rows * h + 3) / 4), 1, 1 };
}

test "TF_DS_AUX: hip, triton, or the kernels listed" {
    try std.testing.expectEqual(Which{}, try Which.parse("hip"));
    try std.testing.expectEqual(Which.triton, try Which.parse("triton"));
    try std.testing.expectEqual(Which{ .attn = true, .index = false, .hc = true, .gate = false, .idxw = false, .rope = false }, try Which.parse("attn,hc"));
    try std.testing.expectEqual(Which{ .attn = true, .index = true, .hc = true, .gate = false, .idxw = false, .rope = false }, try Which.parse("attn,index,hc"));
    try std.testing.expectEqual(Which{ .attn = false, .index = false, .hc = false, .gate = true, .idxw = false, .rope = true }, try Which.parse("rope,gate"));
    try std.testing.expectError(error.BadSetting, Which.parse("attn,mla"));
    try std.testing.expectError(error.BadSetting, Which.parse(""));
    var b: [32]u8 = undefined;
    try std.testing.expectEqualStrings("index,hc,gate,idxw,rope", (Which{ .attn = false }).name(&b));
    try std.testing.expectEqualStrings("attn,index,hc", (try Which.parse("attn,index,hc")).name(&b));
    try std.testing.expectEqualStrings("hip", (Which{}).name(&b));
    try std.testing.expectEqualStrings("triton", Which.triton.name(&b));
    // the longest list (all but one) fits the 32-byte buffers the logs and the handshake name it in
    try std.testing.expectEqualStrings("attn,index,hc,gate,idxw", (Which{ .rope = false }).name(&b));
}

test "the grids follow w-tri's launches" {
    // 2048 prompt rows over 8192 keys (128 tiles): 256 groups x 2 splits (512 WGs, 64 tiles/WG);
    // 1024 rows over 16384 keys (256 tiles): 128 groups x 4 splits (512 WGs, 64 tiles/WG);
    // small-nt / small-row shapes keep the 240-WG baseline without over-splitting Q loads.
    try std.testing.expectEqual([3]u32{ 256, 2, 1 }, indexGrid(2048, 128));
    try std.testing.expectEqual([3]u32{ 128, 4, 1 }, indexGrid(1024, 256));
    try std.testing.expectEqual([3]u32{ 5, 48, 1 }, indexGrid(37, 65));
    try std.testing.expectEqual([3]u32{ 1, 128, 1 }, indexGrid(1, 128));
    try std.testing.expectEqual([3]u32{ 3, 80, 1 }, indexGrid(17, 128));
    try std.testing.expectEqual([3]u32{ 10, 1, 1 }, hcGrid(1));
    try std.testing.expectEqual([3]u32{ 640, 1, 1 }, hcGrid(2048));
    // the router gate: (ceil(rows / 64), ne / 128); the indexer's weights (ne 32): ceil(rows / 32)
    try std.testing.expectEqual([3]u32{ 16, 6, 1 }, gateGrid(2048, 384));
    try std.testing.expectEqual([3]u32{ 1, 6, 1 }, gateGrid(17, 384));
    try std.testing.expectEqual([3]u32{ 64, 1, 1 }, gateGrid(2048, 32));
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, gateGrid(24, 32));
    // rope_heads: rows x heads x rd / 8 threads (aux_rope.hip: ceil(rows h rd / 8 / 256))
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, ropeGrid(1, 32, 64));
    try std.testing.expectEqual([3]u32{ 2048, 1, 1 }, ropeGrid(2048, 32, 64));
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, ropeGrid(6, 1, 64));
}
