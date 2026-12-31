//! The family's kernel sets from the AMD kit (HIP builds only: model.zig's HIP branch; a CUDA build never references
//! this file). The helpers are glue.* (glue.hip), aux.* (aux*.hip), dense.* (dense.hip), and fitq2.*
//! (fitq2_moe.hip, fitq2_linear.hip) in the kit's registry; each is bound with the parameter list its launcher packs, so
//! a kernel whose compiled arguments differ from that packing refuses the model's open (AbiMismatch naming it), and in
//! strict mode every launch is checked again against its metadata (zig/src/gpu/hip/kit.zig). A host test runs every
//! launcher and holds its packing to these lists. The kit owns every module: the sets' unload leaves them.
const std = @import("std");
const gpu = @import("gpu");
const ops_mod = @import("ops.zig");
const exact_mod = @import("exact.zig");
const weights = @import("weights.zig");
const tri_aux = @import("tri_aux.zig");
const dense_mod = @import("dense.zig");
const fitq_experts = @import("fitq_experts.zig");
const fitq_linear = @import("fitq_linear.zig");
const vit_hip = @import("vit_hip.zig");

/// The parameter lists, field for field in the order ops.zig and exact.zig add them (u64: a device address or a u64).
pub const params = struct {
    pub const Convert = extern struct { in: u64, out: u64, count: u64 };
    pub const Add2Bf16 = extern struct { g0: u64, g1: u64, out: u64, count: u64 };
    pub const TopkI64 = extern struct { keys: u64, ks: i64, n: i32, k: i32, top: u64 };
    pub const TopkIndices = extern struct { score: u64, ss: i64, n: i32, k: i32, vis: u64, out: u64 };
    pub const ScatterRows = extern struct { src: u64, src_ld: i64, idx: u64, dst: u64, dst_ld: i64, bytes: i64, rows: i32 };
    pub const ScatterPairF32 = extern struct { src1: u64, src2: u64, idx: u64, dst1: u64, dst2: u64, elems: i32, rows: i32 };
    pub const CandFast = extern struct { score: u64, ss: i64, nb: i32, bsize: i32, vis: u64, out: u64, os: i64 };
    pub const IotaVis = extern struct { vis: u64, out: u64, nb: i32 };
    pub const BlockMax = extern struct { score: u64, ss: i64, width: i32, bsize: i32, vis: u64, out: u64, os: i64, nb: i32 };
    pub const PoolPick = extern struct { bmax: u64, bs: i64, nb: i32, idx: u64, k: i32, mask: u64, ms: i64, cblk: u64 };
    pub const ApplyPool = extern struct { score: u64, ss: i64, width: i32, bsize: i32, mask: u64, ms: i64 };
    pub const StridedCopy = extern struct { src: u64, dst: u64, outer: u64, middle: u64, inner: u64, src_outer: u64, src_middle: u64, dst_outer: u64, dst_middle: u64 };
    pub const GatherRows = extern struct { src: u64, dst: u64, idx: u64, rows: u64, src_rows: u64, bytes: u64, invalid: u64 };
    pub const CopyRows16 = extern struct { src: u64, src_ld: u64, dst: u64, dst_ld: u64, n16: u64 };
    pub const ArgmaxRows = extern struct { logits: u64, ld: u64, n: i32, out: u64 };
    pub const HeadLocal = extern struct { logits: u64, ld: u64, n: i32, id_base: u32, out: u64 };
    pub const DsparkConf = extern struct { xc: u64, markov_embed: u64, out_ids: u64, confw: u64, conf_out: u64, d: i32, rank: i32, steps: i32, xc_stride: i32, n_streams: i32, vocab: i64 };
    pub const EmbedInitInt8Row = extern struct { emb_u8: u64, emb_scale: u64, ids: u64, h: u64, pre: u64, d: i32, hc: i32 };
    pub const Clock = extern struct { buf: u64, tag: u32, reset: u32, cap: u32, ns_q32: u64 };
    pub const L2Prefetch = extern struct { pf: ops_mod.Prefetch, delay_ns: i64, wave_ns: i64 };
    pub const RmsNorm = extern struct { x: u64, ldx: i64, w: u64, out: u64, ldo: i64, rows: i32, d: i32, factor: f32, eps: f32 };
    pub const Compress2 = extern struct { kv: u64, score: u64, out: u64, g: i32, c: i32 };
    pub const Rope = extern struct { x: u64, ldx: i64, off: i32, cos: u64, sin: u64, pos: u64, n: i32, half: i32, inverse: i32 };
    pub const Bf16Scale = extern struct { in: u64, out: u64, count: u64, scale: f32 };
    // w-tri's kernels for Triton launches (tri_aux.zig): one by-value struct each
    pub const AuxAttn = extern struct { a: tri_aux.AttnArgs };
    pub const AuxAttnRot1024 = extern struct { a: tri_aux.AttnRot1024Args };
    pub const AuxAttnMerge = extern struct { a: tri_aux.AttnMergeArgs };
    pub const AuxIndex = extern struct { a: tri_aux.IndexArgs };
    pub const AuxIndexDec = extern struct { a: tri_aux.IndexDecArgs };
    pub const AuxIndexApprox = extern struct { a: tri_aux.IndexApproxArgs };
    pub const AuxTopkPruned = extern struct { a: tri_aux.TopkPrunedArgs };
    pub const AuxTopkSel = extern struct { a: tri_aux.TopkSelArgs };
    pub const AuxScoreKeys = extern struct { a: tri_aux.ScoreKeysArgs };
    pub const AuxHcMix = extern struct { a: tri_aux.HcMixArgs };
    pub const AuxHcMixC = extern struct { a: tri_aux.HcMixCArgs };
    pub const AuxHcFinish = extern struct { a: tri_aux.HcFinishArgs };
    pub const AuxHcFinishRot = extern struct { a: tri_aux.HcFinishRotArgs };
    pub const AuxHcPost = extern struct { a: tri_aux.HcPostArgs };
    pub const AuxHcCollapse = extern struct { a: tri_aux.HcCollapseArgs };
    pub const AuxEmbedInit = extern struct { a: tri_aux.EmbedInitArgs };
    pub const AuxTriRmsnorm = extern struct { a: tri_aux.TriRmsnormArgs };
    pub const AuxGatherCompress2Rmsnorm = extern struct { a: tri_aux.GatherCompress2RmsnormArgs };
    pub const AuxEngramGate = extern struct { a: tri_aux.EngramGateArgs };
    pub const AuxGate = extern struct { a: tri_aux.GateArgs };
    pub const AuxRoute = extern struct { a: tri_aux.RouteArgs };
    pub const AuxRowmmParts = extern struct { a: tri_aux.RowmmPartsArgs };
    pub const AuxRowmm2 = extern struct { a: tri_aux.Rowmm2Args };
    pub const AuxRopeHeads = extern struct { a: tri_aux.RopeHeadsArgs };
    pub const AuxKvNormRope = extern struct { a: tri_aux.KvNormRopeArgs };
    pub const AuxRmsnormRopeFp4Store = extern struct { a: tri_aux.RmsnormRopeFp4StoreArgs };
    pub const AuxRopeFp4QdP2 = extern struct { a: tri_aux.RopeFp4QdP2Args };
    pub const AuxMarkovRace = extern struct { a: tri_aux.MarkovRaceArgs };
    pub const AuxMarkovBias = extern struct { a: tri_aux.MarkovBiasArgs };
    pub const AuxMarkovPackI8 = extern struct { a: tri_aux.MarkovPackI8Args };
    pub const AuxMarkovBiasI8 = extern struct { a: tri_aux.MarkovBiasI8Args };
    pub const AuxMarkovFusedI8 = extern struct { a: tri_aux.MarkovFusedI8Args };
    pub const AuxMarkovScore = extern struct { a: tri_aux.MarkovScoreArgs };
    pub const AuxMarkovFinish = extern struct { a: tri_aux.MarkovFinishArgs };
    pub const AuxMarkovPick = extern struct { a: tri_aux.MarkovPickArgs };

    // dense.zig (dense.hip)
    pub const DenseGemv = extern struct { w: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const DenseGemvBf16 = extern struct { w: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64 };
    pub const DenseGemmWmmaF32 = extern struct { w: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const DenseGemmWmmaBf16 = extern struct { w: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64 };
    pub const DenseSwiglu = extern struct { g: u64, u: u64, ld: i64, h: u64, ldh: i64, rows: i32, width: i32, limit: f32 };
    // fitq_experts.zig: fitq2.moe.* kernels (240 B Fq2Args, plus fused RouteArgs + Fq2Args)
    pub const Fitq2Moe = extern struct { a: fitq_experts.Fq2Args };
    pub const Fitq2RouteDecFused = extern struct { rt: tri_aux.RouteArgs, moe: fitq_experts.Fq2Args };
    // fitq_linear.zig (fitq2_linear.hip): native FITQ 2.0 Block-128 linears & head
    pub const FitqRotQ = extern struct { x: u64, sign_in: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, k: i32, ldx: i64 };
    pub const FitqRotQ2 = extern struct { x: u64, sign_in1: u64, sign_in2: u64, act_i8_1: u64, act_scale_1: u64, act_i8_2: u64, act_scale_2: u64, rows: i32, k: i32, ldx: i64 };
    pub const FitqRotQRope = extern struct { x: u64, sign_in: u64, cos_t: u64, sin_t: u64, pos: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, groups: i32, rd: i32, ldx: i64 };
    pub const FitqRmsnormRotQ256 = extern struct { x: u64, w_norm: u64, out_norm: u64, sign_in: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, k: i32, ldx: i64, ldo: i64, eps: f32 };
    pub const FitqAttnRot1024 = extern struct { a: fitq_linear.AttnRot1024Args };
    pub const FitqLinDecT4F32 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n: i32, k: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32, accumulate: i32 };
    pub const Fitq2PackPlain8To4 = extern struct { src_streams: u64, src_s_row: u64, dst_streams: u64, dst_s_row: u64, n: i32, k: i32 };
    pub const FitqLinDecT4Bf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n: i32, k: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinDecT4Bf16Rope = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, cos_t: u64, sin_t: u64, pos: u64, n: i32, k: i32, rows: i32, rd: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqWoaDecT4Bf16 = extern struct { st0: u64, st1: u64, st2: u64, st3: u64, sr0: u64, sr1: u64, sr2: u64, sr3: u64, os0: u64, os1: u64, os2: u64, os3: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n_group: i32, k: i32, groups: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinPreT4F32 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32, accumulate: i32 };
    pub const FitqLinPreT4Bf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinPrePairPlain8Bf16 = extern struct {
        streams1: u64, s_row1: u64, out_signs1: u64, act_i8_1: u64, act_scale_1: u64, y1: u64,
        streams2: u64, s_row2: u64, out_signs2: u64, act_i8_2: u64, act_scale_2: u64, y2: u64,
        m: i32, n1: i32, n2: i32, k: i32, ldy1: i64, ldy2: i64, unit1: f32, unit2: f32,
    };
    pub const FitqLinPreAddBf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, add_src: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinPreT4Bf16Rope = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, cos_t: u64, sin_t: u64, pos: u64, m: i32, n: i32, k: i32, rd: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const Fitq2DecSmall2 = extern struct { streams1: u64, s_row1: u64, streams2: u64, s_row2: u64, act_i8: u64, act_scale: u64, act_sum: u64, y1_rot: u64, y2_rot: u64, n1: i32, n2: i32, k: i32, rows: i32, unit1: f32, unit2: f32, c_shift: f32 };
    pub const Fitq2DecSmall2Plain8 = extern struct { streams1: u64, s_row1: u64, streams2: u64, s_row2: u64, act_i8_1: u64, act_scale_1: u64, act_i8_2: u64, act_scale_2: u64, y1_rot: u64, y2_rot: u64, n1: i32, n2: i32, k: i32, rows: i32, unit1: f32, unit2: f32 };
    pub const Fitq2DecSmall2Unrot2 = extern struct { streams1: u64, s_row1: u64, out_signs1: u64, out1: u64, streams2: u64, s_row2: u64, out_signs2: u64, out2: u64, act_i8: u64, act_scale: u64, act_sum: u64, y1_rot: u64, y2_rot: u64, done_cnt: u64, n1: i32, n2: i32, k: i32, rows: i32, ldo1: i64, ldo2: i64, unit1: f32, unit2: f32, c_shift: f32 };
    pub const Fitq2DecSmall2Unrot2Plain8 = extern struct { streams1: u64, s_row1: u64, out_signs1: u64, out1: u64, streams2: u64, s_row2: u64, out_signs2: u64, out2: u64, act_i8_1: u64, act_scale_1: u64, act_i8_2: u64, act_scale_2: u64, y1_rot: u64, y2_rot: u64, done_cnt: u64, n1: i32, n2: i32, k: i32, rows: i32, ldo1: i64, ldo2: i64, unit1: f32, unit2: f32 };
    pub const Fitq2DecSmall2SwigluFq4 = extern struct { streams1: u64, s_row1: u64, out_signs1: u64, streams3: u64, s_row3: u64, out_signs3: u64, sign_in_w2: u64, act_i8_in: u64, act_scale_in: u64, act_sum_in: u64, y1_rot: u64, y3_rot: u64, done_cnt: u64, out_act_i8: u64, out_act_scale: u64, out_act_sum: u64, n: i32, k: i32, rows: i32, unit1: f32, unit3: f32, c_shift: f32, limit: f32 };
    pub const Fitq2Unrot2Bf16 = extern struct { y1_rot: u64, out_signs1: u64, out1: u64, y2_rot: u64, out_signs2: u64, out2: u64, n1: i32, n2: i32, rows: i32, ldo1: i64, ldo2: i64 };
    pub const Fitq2UnrotSwigluRotQ = extern struct { y1_rot: u64, out_signs1: u64, y3_rot: u64, out_signs3: u64, sign_in_w2: u64, act_i8: u64, act_scale: u64, act_sum: u64, n: i32, rows: i32, limit: f32 };
    pub const Fitq2SharedSwigluPre128 = extern struct {
        streams1: u64, s_row1: u64, out_signs1: u64,
        streams3: u64, s_row3: u64, out_signs3: u64,
        sign_in_w2: u64,
        act_i8: u64, act_scale: u64, act_sum: u64,
        out_act_i8: u64, out_act_scale: u64, out_act_sum: u64,
        m: i32, n: i32, k: i32,
        unit1: f32, unit3: f32, c_shift: f32, limit: f32,
    };
    pub const Fitq2WoaRotQ = extern struct {
        st0: u64, st1: u64, st2: u64, st3: u64,
        sr0: u64, sr1: u64, sr2: u64, sr3: u64,
        os0: u64, os1: u64, os2: u64, os3: u64,
        sign_in_wob: u64,
        act_i8: u64, act_scale: u64, act_sum: u64,
        out_act_i8: u64, out_act_scale: u64, out_act_sum: u64,
        n_group: i32, k: i32, groups: i32, rows: i32,
        ldy: i64, unit: f32, c_shift: f32,
    };
};

/// The by-value kernel arguments have one definition for hipcc and Zig: abi.h's structs. The family's Zig structs must
/// lay every field where abi.h does (and be as large), or this file does not compile.
fn sameLayout(comptime Z: type, comptime C: type) void {
    if (@sizeOf(Z) != @sizeOf(C)) @compileError(@typeName(Z) ++ " and abi.h's " ++ @typeName(C) ++ " differ in size");
    for (@typeInfo(Z).@"struct".field_names) |name| {
        if (@offsetOf(Z, name) != @offsetOf(C, name)) @compileError(@typeName(Z) ++ "." ++ name ++ " is not where abi.h puts it");
    }
}

comptime {
    const C = gpu.kernel_abi;
    sameLayout(ops_mod.Prefetch, C.tf_ds_prefetch);
    sameLayout(tri_aux.AttnArgs, C.tf_ds_aux_attn_args);
    sameLayout(tri_aux.AttnRot1024Args, C.tf_ds_aux_attn_rot1024_args);
    sameLayout(tri_aux.AttnMergeArgs, C.tf_ds_aux_attn_merge_args);
    sameLayout(tri_aux.IndexArgs, C.tf_ds_aux_index_args);
    sameLayout(tri_aux.IndexDecArgs, C.tf_ds_aux_index_dec_args);
    sameLayout(tri_aux.IndexApproxArgs, C.tf_ds_aux_index_approx_args);
    sameLayout(tri_aux.TopkPrunedArgs, C.tf_ds_aux_topk_pruned_args);
    sameLayout(tri_aux.TopkSelArgs, C.tf_ds_aux_topk_sel_args);
    sameLayout(tri_aux.ScoreKeysArgs, C.tf_ds_aux_score_keys_args);
    sameLayout(fitq_linear.AttnRot1024Args, C.tf_ds_fitq_attn_rot1024_args);
    sameLayout(tri_aux.HcMixArgs, C.tf_ds_aux_hc_mix_args);
    sameLayout(tri_aux.HcMixCArgs, C.tf_ds_aux_hc_mix_c_args);
    sameLayout(tri_aux.HcFinishArgs, C.tf_ds_aux_hc_finish_args);
    sameLayout(tri_aux.HcFinishRotArgs, C.tf_ds_aux_hc_finish_rot_args);
    sameLayout(tri_aux.HcPostArgs, C.tf_ds_aux_hc_post_args);
    sameLayout(tri_aux.HcCollapseArgs, C.tf_ds_aux_hc_collapse_args);
    sameLayout(tri_aux.EmbedInitArgs, C.tf_ds_aux_embed_init_args);
    sameLayout(tri_aux.TriRmsnormArgs, C.tf_ds_aux_tri_rmsnorm_args);
    sameLayout(tri_aux.GatherCompress2RmsnormArgs, C.tf_ds_aux_gather_compress2_rmsnorm_args);
    sameLayout(tri_aux.EngramGateArgs, C.tf_ds_aux_engram_gate_args);
    sameLayout(tri_aux.RouteArgs, C.tf_ds_aux_route_args);
    sameLayout(tri_aux.RowmmPartsArgs, C.tf_ds_aux_rowmm_parts_args);
    sameLayout(tri_aux.Rowmm2Args, C.tf_ds_aux_rowmm2_args);
    sameLayout(tri_aux.GateArgs, C.tf_ds_aux_gate_args);
    sameLayout(tri_aux.RopeHeadsArgs, C.tf_ds_aux_rope_heads_args);
    sameLayout(tri_aux.KvNormRopeArgs, C.tf_ds_aux_kv_norm_rope_args);
    sameLayout(tri_aux.RmsnormRopeFp4StoreArgs, C.tf_ds_aux_rmsnorm_rope_fp4_store_args);
    sameLayout(tri_aux.RopeFp4QdP2Args, C.tf_ds_aux_rope_fp4qd_p2_args);
    sameLayout(tri_aux.MarkovKey, C.tf_ds_markov_key);
    sameLayout(tri_aux.MarkovRaceArgs, C.tf_ds_aux_markov_race_args);
    sameLayout(tri_aux.MarkovBiasArgs, C.tf_ds_aux_markov_bias_args);
    sameLayout(tri_aux.MarkovPackI8Args, C.tf_ds_aux_markov_pack_i8_args);
    sameLayout(tri_aux.MarkovBiasI8Args, C.tf_ds_aux_markov_bias_i8_args);
    sameLayout(tri_aux.MarkovFusedI8Args, C.tf_ds_aux_markov_fused_i8_args);
    sameLayout(tri_aux.MarkovScoreArgs, C.tf_ds_aux_markov_score_args);
    sameLayout(tri_aux.MarkovFinishArgs, C.tf_ds_aux_markov_finish_args);
    sameLayout(tri_aux.MarkovPickArgs, C.tf_ds_aux_markov_pick_args);
    sameLayout(fitq_experts.ExpertDesc, C.tf_ds_fq2_expert_desc);
    sameLayout(fitq_experts.Fq2Args, C.tf_ds_fitq2_moe_args);
}

fn bind(kit: *const gpu.Kit, comptime id: []const u8, comptime P: type) !gpu.Function {
    return (try gpu.Kernel(id, P).bind(kit, &.{})).f;
}

/// A kernel the kit may leave out (its feature is off): null when absent, AbiMismatch when present but different.
fn optional(kit: *const gpu.Kit, comptime id: []const u8, comptime P: type) !?gpu.Function {
    if (kit.find(id, &.{}) == null) return null;
    return try bind(kit, id, P);
}

fn optionalSpec(kit: *const gpu.Kit, comptime id: []const u8, comptime P: type, spec: []const gpu.kit.SpecItem) !?gpu.Function {
    if (kit.find(id, spec) == null) return null;
    return (try gpu.Kernel(id, P).bind(kit, spec)).f;
}

/// dense.hip's kernels (the dense projections of a checkpoint that has them): null when the kit has neither, an
/// error when it has only one of them.
pub fn dense(kit: *const gpu.Kit) !?dense_mod.Kernels {
    const gemv = try optional(kit, "dense.gemv", params.DenseGemv);
    const swiglu = try optional(kit, "dense.swiglu", params.DenseSwiglu);
    if (gemv == null and swiglu == null) return null;
    return .{
        .gemv = gemv orelse return error.MissingKernel,
        .swiglu = swiglu orelse return error.MissingKernel,
        .gemv_bf16 = try optional(kit, "dense.gemv_bf16", params.DenseGemvBf16),
        .gemm_wmma_128_f32 = try optional(kit, "dense.gemm_wmma_128_f32", params.DenseGemmWmmaF32),
        .gemm_wmma_64_f32 = try optional(kit, "dense.gemm_wmma_64_f32", params.DenseGemmWmmaF32),
        .gemm_wmma_128_bf16 = try optional(kit, "dense.gemm_wmma_128_bf16", params.DenseGemmWmmaBf16),
        .gemm_wmma_64_bf16 = try optional(kit, "dense.gemm_wmma_64_bf16", params.DenseGemmWmmaBf16),
    };
}

/// fitq2_moe.hip kernels (FITQ 2.0 mixed-code routed experts): null when absent from the kit.
pub fn fitqExperts(kit: *const gpu.Kit) !?fitq_experts.Kernels {
    const p2 = params.Fitq2Moe;
    const rot_in = try optional(kit, "fitq2.moe.rot_in", p2) orelse return null;
    return .{
        .rot_in = rot_in,
        .rot_in_route = try optional(kit, "fitq2.moe.rot_in_route", p2),
        .dec_route = try bind(kit, "fitq2.moe.dec_route", p2),
        .route_dec_fused = try optional(kit, "fitq2.moe.route_dec_fused", params.Fitq2RouteDecFused),
        .pre_route = try bind(kit, "fitq2.moe.pre_route", p2),
        .gateup_dec = try bind(kit, "fitq2.moe.gateup_dec", p2),
        .gateup_dec_fq2 = try optional(kit, "fitq2.moe.gateup_dec_fq2", p2),
        .down_dec = try bind(kit, "fitq2.moe.down_dec", p2),
        .down_dec_fq2 = try optional(kit, "fitq2.moe.down_dec_fq2", p2),
        .gateup_pre = try bind(kit, "fitq2.moe.gateup_pre", p2),
        .gateup_pre128 = try optional(kit, "fitq2.moe.gateup_pre128", p2),
        .down_pre = try bind(kit, "fitq2.moe.down_pre", p2),
        .down_pre_bf16 = try optional(kit, "fitq2.moe.down_pre_bf16", p2),
        .down_pre128 = try optional(kit, "fitq2.moe.down_pre128", p2),
        .down_pre128_bf16 = try optional(kit, "fitq2.moe.down_pre128_bf16", p2),
        .combine = try bind(kit, "fitq2.moe.combine", p2),
        .combine_add = try optional(kit, "fitq2.moe.combine_add", p2),
        .combine_bf16 = try optional(kit, "fitq2.moe.combine_bf16", p2),
        .combine_out_f16 = try optional(kit, "fitq2.moe.combine_out_f16", p2),
        .combine_add_out_f16 = try optional(kit, "fitq2.moe.combine_add_out_f16", p2),
    };
}

/// fitq2_linear.hip's kernels (native FITQ 2.0 Block-128 linears & head): null when absent from the kit.
pub fn fitqLinear(kit: *const gpu.Kit) !?fitq_linear.Kernels {
    const p = params;
    const rot_b128 = try optional(kit, "fitq2.lin.rot_q_b128", p.FitqRotQ) orelse return null;
    return .{
        .fq2_rot_q_b128 = rot_b128,
        .fq2_rot_q2_b128 = try optional(kit, "fitq2.lin.rot_q2_b128", p.FitqRotQ2),
        .fq2_rmsnorm_rot_q_b128 = try optional(kit, "fitq2.lin.rmsnorm_rot_q_b128", p.FitqRmsnormRotQ256),
        .fq2_woa_rot_q_b128 = try optional(kit, "fitq2.lin.woa_rot_q_b128", p.FitqRotQ),
        .fq2_woa_rot_q_b128_rope = try optional(kit, "fitq2.lin.woa_rot_q_b128_rope", p.FitqRotQRope),
        .fq2_attn_merge_rope_rot_b128 = try optional(kit, "fitq2.lin.attn_merge_rope_rot_b128", p.FitqAttnRot1024),
        .fq2_dec_fq3p5_f32 = try optional(kit, "fitq2.lin.dec_fq3p5_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq3p5_bf16 = try optional(kit, "fitq2.lin.dec_fq3p5_bf16", p.FitqLinDecT4Bf16),
        .fq2_dec_fq3p5_f16 = try optional(kit, "fitq2.lin.dec_fq3p5_f16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq3p5_f32 = try optional(kit, "fitq2.lin.pre_fq3p5_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq3p5_bf16 = try optional(kit, "fitq2.lin.pre_fq3p5_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq4_f32 = try optional(kit, "fitq2.lin.dec_fq4_f32", p.FitqLinDecT4F32),
        .fq2_dec_m32_fq4_f32 = try optional(kit, "fitq2.lin.dec_m32_fq4_f32", p.FitqLinDecT4F32),
        .fq2_dec_m32_fq4_f16 = try optional(kit, "fitq2.lin.dec_m32_fq4_f16", p.FitqLinDecT4Bf16),
        .fq2_dec_fq4_bf16 = try optional(kit, "fitq2.lin.dec_fq4_bf16", p.FitqLinDecT4Bf16),
        .fq2_dec_fq4_f16 = try optional(kit, "fitq2.lin.dec_fq4_f16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq4_f32 = try optional(kit, "fitq2.lin.pre_fq4_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq4_bf16 = try optional(kit, "fitq2.lin.pre_fq4_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq5_f32 = try optional(kit, "fitq2.lin.dec_fq5_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq5_bf16 = try optional(kit, "fitq2.lin.dec_fq5_bf16", p.FitqLinDecT4Bf16),
        .fq2_dec_fq5_f16 = try optional(kit, "fitq2.lin.dec_fq5_f16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq5_f32 = try optional(kit, "fitq2.lin.pre_fq5_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq5_bf16 = try optional(kit, "fitq2.lin.pre_fq5_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq5p5_f32 = try optional(kit, "fitq2.lin.dec_fq5p5_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq5p5_bf16 = try optional(kit, "fitq2.lin.dec_fq5p5_bf16", p.FitqLinDecT4Bf16),
        .fq2_dec_fq5p5_f16 = try optional(kit, "fitq2.lin.dec_fq5p5_f16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq5p5_f32 = try optional(kit, "fitq2.lin.pre_fq5p5_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq5p5_bf16 = try optional(kit, "fitq2.lin.pre_fq5p5_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq6_f32 = try optional(kit, "fitq2.lin.dec_fq6_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq6_bf16 = try optional(kit, "fitq2.lin.dec_fq6_bf16", p.FitqLinDecT4Bf16),
        .fq2_dec_fq6_f16 = try optional(kit, "fitq2.lin.dec_fq6_f16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq6_f32 = try optional(kit, "fitq2.lin.pre_fq6_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq6_bf16 = try optional(kit, "fitq2.lin.pre_fq6_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_plain8_f32 = try optional(kit, "fitq2.lin.dec_plain8_f32", p.FitqLinDecT4F32),
        .fq2_dec_plain8_bf16 = try optional(kit, "fitq2.lin.dec_plain8_bf16", p.FitqLinDecT4Bf16),
        .fq2_dec_plain8_f16 = try optional(kit, "fitq2.lin.dec_plain8_f16", p.FitqLinDecT4Bf16),
        .fq2_pre_plain8_f32 = try optional(kit, "fitq2.lin.pre_plain8_f32", p.FitqLinPreT4F32),
        .fq2_pre_plain8_bf16 = try optional(kit, "fitq2.lin.pre_plain8_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre_plain8_pair2_bf16 = try optional(kit, "fitq2.lin.pre_plain8_pair2_bf16", p.FitqLinPrePairPlain8Bf16),
        .fq2_dec_fq3p5_bf16_rope = try optional(kit, "fitq2.lin.dec_fq3p5_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .fq2_pre_fq3p5_bf16_rope = try optional(kit, "fitq2.lin.pre_fq3p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_dec_fq4_bf16_rope = try optional(kit, "fitq2.lin.dec_fq4_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .fq2_dec_m32_fq4_bf16_rope = try optional(kit, "fitq2.lin.dec_m32_fq4_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .fq2_pre_fq4_bf16_rope = try optional(kit, "fitq2.lin.pre_fq4_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_dec_fq5p5_bf16_rope = try optional(kit, "fitq2.lin.dec_fq5p5_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .fq2_pre_fq5p5_bf16_rope = try optional(kit, "fitq2.lin.pre_fq5p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_dec_fq6_bf16_rope = try optional(kit, "fitq2.lin.dec_fq6_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .fq2_pre_fq6_bf16_rope = try optional(kit, "fitq2.lin.pre_fq6_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_dec_plain8_bf16_rope = try optional(kit, "fitq2.lin.dec_plain8_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .fq2_pre_plain8_bf16_rope = try optional(kit, "fitq2.lin.pre_plain8_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_woa_dec_fq3p5_bf16 = try optional(kit, "fitq2.lin.woa_dec_fq3p5_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre_fq3p5_bf16 = try optional(kit, "fitq2.lin.woa_pre_fq3p5_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_dec_fq4_bf16 = try optional(kit, "fitq2.lin.woa_dec_fq4_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_dec_fq4_rot_q_b128 = try optional(kit, "fitq2.lin.woa_dec_fq4_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_dec_m32_fq4_rot_q_b128 = try optional(kit, "fitq2.lin.woa_dec_m32_fq4_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre_fq4_bf16 = try optional(kit, "fitq2.lin.woa_pre_fq4_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_dec_plain8_bf16 = try optional(kit, "fitq2.lin.woa_dec_plain8_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_dec_plain8_rot_q_b128 = try optional(kit, "fitq2.lin.woa_dec_plain8_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre_plain8_bf16 = try optional(kit, "fitq2.lin.woa_pre_plain8_bf16", p.FitqWoaDecT4Bf16),
        .fq2_head_fq4_f32 = try optional(kit, "fitq2.lin.head_fq4_f32", p.FitqLinDecT4F32),
        .fq2_head_fq5_f32 = try optional(kit, "fitq2.lin.head_fq5_f32", p.FitqLinDecT4F32),
        .fq2_head_fq6_f32 = try optional(kit, "fitq2.lin.head_fq6_f32", p.FitqLinDecT4F32),
        .fq2_head_plain8_f32 = try optional(kit, "fitq2.lin.head_plain8_f32", p.FitqLinDecT4F32),
        .fq2_head_plain8_m32_f32 = try optional(kit, "fitq2.lin.head_plain8_m32_f32", p.FitqLinDecT4F32),
        .fq2_head_plain4_f32 = try optional(kit, "fitq2.lin.head_plain4_f32", p.FitqLinDecT4F32),
        .fq2_head_plain4_m32_f32 = try optional(kit, "fitq2.lin.head_plain4_m32_f32", p.FitqLinDecT4F32),
        .fq2_pack_plain8_to_plain4 = try optional(kit, "fitq2.lin.pack_plain8_to_plain4", p.Fitq2PackPlain8To4),
        .fq2_dec_small2_fq4 = try optional(kit, "fitq2.lin.dec_small2_fq4", p.Fitq2DecSmall2),
        .fq2_dec_small2_m32_fq4 = try optional(kit, "fitq2.lin.dec_small2_m32_fq4", p.Fitq2DecSmall2),
        .fq2_dec_small2_fq5 = try optional(kit, "fitq2.lin.dec_small2_fq5", p.Fitq2DecSmall2),
        .fq2_dec_small2_plain8 = try optional(kit, "fitq2.lin.dec_small2_plain8", p.Fitq2DecSmall2Plain8),
        .fq2_dec_small2_unrot2_fq4 = try optional(kit, "fitq2.lin.dec_small2_unrot2_fq4", p.Fitq2DecSmall2Unrot2),
        .fq2_dec_small2_unrot2_fq5 = try optional(kit, "fitq2.lin.dec_small2_unrot2_fq5", p.Fitq2DecSmall2Unrot2),
        .fq2_dec_small2_unrot2_plain8 = try optional(kit, "fitq2.lin.dec_small2_unrot2_plain8", p.Fitq2DecSmall2Unrot2Plain8),
        .fq2_dec_small2_swiglu_rot_q_fq4 = try optional(kit, "fitq2.lin.dec_small2_swiglu_rot_q_fq4", p.Fitq2DecSmall2SwigluFq4),
        .fq2_unrot2_bf16 = try optional(kit, "fitq2.lin.unrot2_bf16", p.Fitq2Unrot2Bf16),
        .fq2_unrot_swiglu_rot_q_b128 = try optional(kit, "fitq2.lin.unrot_swiglu_rot_q_b128", p.Fitq2UnrotSwigluRotQ),
        .fq2_pre128_fq3p5_f32 = try optional(kit, "fitq2.lin.pre128_fq3p5_f32", p.FitqLinPreT4F32),
        .fq2_pre128_fq3p5_bf16 = try optional(kit, "fitq2.lin.pre128_fq3p5_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_fq4_f32 = try optional(kit, "fitq2.lin.pre128_fq4_f32", p.FitqLinPreT4F32),
        .fq2_pre128_fq4_bf16 = try optional(kit, "fitq2.lin.pre128_fq4_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_fq5_f32 = try optional(kit, "fitq2.lin.pre128_fq5_f32", p.FitqLinPreT4F32),
        .fq2_pre128_fq5_bf16 = try optional(kit, "fitq2.lin.pre128_fq5_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_fq5p5_f32 = try optional(kit, "fitq2.lin.pre128_fq5p5_f32", p.FitqLinPreT4F32),
        .fq2_pre128_fq5p5_bf16 = try optional(kit, "fitq2.lin.pre128_fq5p5_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_fq6_f32 = try optional(kit, "fitq2.lin.pre128_fq6_f32", p.FitqLinPreT4F32),
        .fq2_pre128_fq6_bf16 = try optional(kit, "fitq2.lin.pre128_fq6_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_plain8_f32 = try optional(kit, "fitq2.lin.pre128_plain8_f32", p.FitqLinPreT4F32),
        .fq2_pre128_plain8_bf16 = try optional(kit, "fitq2.lin.pre128_plain8_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_plain8_pair2_bf16 = try optional(kit, "fitq2.lin.pre128_plain8_pair2_bf16", p.FitqLinPrePairPlain8Bf16),
        .fq2_pre128_plain8_add_bf16 = try optional(kit, "fitq2.lin.pre128_plain8_add_bf16", p.FitqLinPreAddBf16),
        .fq2_pre128_fq3p5_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq3p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_fq4_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq4_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_fq5p5_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq5p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_fq6_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq6_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_plain8_bf16_rope = try optional(kit, "fitq2.lin.pre128_plain8_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_woa_pre128_fq3p5_bf16 = try optional(kit, "fitq2.lin.woa_pre128_fq3p5_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre128_fq4_bf16 = try optional(kit, "fitq2.lin.woa_pre128_fq4_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre128_plain8_bf16 = try optional(kit, "fitq2.lin.woa_pre128_plain8_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre128_fq3p5_rot_q_b128 = try optional(kit, "fitq2.lin.woa_pre128_fq3p5_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre128_fq4_rot_q_b128 = try optional(kit, "fitq2.lin.woa_pre128_fq4_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre128_plain8_rot_q_b128 = try optional(kit, "fitq2.lin.woa_pre128_plain8_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_shared_swiglu_rot_q_pre128_fq4 = try optional(kit, "fitq2.lin.shared_swiglu_rot_q_pre128_fq4", p.Fitq2SharedSwigluPre128),
    };
}

/// vision.hip's kernels (the tower, for text_image): null when the kit has none of them, an error when only some.
pub fn vision(kit: *const gpu.Kit) !?vit_hip.Kernels {
    const vp = vit_hip.params;
    const scalar_only = if (std.c.getenv("TF_DS_VISION_SCALAR")) |v| (v[0] == '1' and v[1] == 0) else false;
    const bf16_only = scalar_only or (if (std.c.getenv("TF_DS_VISION_BF16")) |v| (v[0] == '1' and v[1] == 0) else false);
    const k: vit_hip.Kernels = .{
        .linear = try optional(kit, "vision.linear", vp.Linear) orelse return if (kit.find("vision.rms_norm", &.{}) == null) null else error.MissingKernel,
        .linear_wmma = if (scalar_only) null else try optional(kit, "vision.linear_wmma", vp.Linear),
        .linear_add_wmma = if (scalar_only) null else try optional(kit, "vision.linear_add_wmma", vp.Linear),
        .rms_norm = try optional(kit, "vision.rms_norm", vp.RmsNorm) orelse return error.MissingKernel,
        .attention = try optional(kit, "vision.attention", vp.Attention) orelse return error.MissingKernel,
        .attention_wmma = if (scalar_only) null else try optional(kit, "vision.attention_wmma", vp.Attention),
        .rope = try optional(kit, "vision.rope", vp.Rope) orelse return error.MissingKernel,
        .add = try optional(kit, "vision.add", vp.Add) orelse return error.MissingKernel,
        .silu_mul = try optional(kit, "vision.silu_mul", vp.SiluMul) orelse return error.MissingKernel,
        .gelu = try optional(kit, "vision.gelu", vp.Gelu) orelse return error.MissingKernel,
        .unfold = try optional(kit, "vision.unfold", vp.Unfold) orelse return error.MissingKernel,
        .span = try optional(kit, "vision.span", vp.Span) orelse return error.MissingKernel,
        .quant_rht128_row = if (bf16_only) null else try optional(kit, "vision.quant_rht128_row", vp.QuantRht128Row),
        .quant_rht128_1024 = if (bf16_only) null else try optional(kit, "vision.quant_rht128_1024", vp.QuantRht128_1024),
        .rms_norm_rht128_q8 = if (bf16_only) null else try optional(kit, "vision.rms_norm_rht128_q8", vp.RmsNormRht128Q8),
        .silu_mul_rht128_q8 = if (bf16_only) null else try optional(kit, "vision.silu_mul_rht128_q8", vp.SiluMulRht128Q8),
        .linear_w8a8 = if (bf16_only) null else try optional(kit, "vision.linear_w8a8", vp.LinearW8a8),
        .linear_add_w8a8 = if (bf16_only) null else try optional(kit, "vision.linear_add_w8a8", vp.LinearW8a8),
        .rope_q8 = if (bf16_only) null else try optional(kit, "vision.rope_q8", vp.RopeQ8),
        .attention_i8qk = if (bf16_only) null else try optional(kit, "vision.attention_i8qk", vp.AttentionI8qk),
    };
    return k;
}

/// Nanoseconds a tick of a `hz` clock in 32.32 fixed point (glue.clock's ns_q32), rounded to nearest.
pub fn nsPerTickQ32(hz: u64) u64 {
    return @intCast(((@as(u128, 1_000_000_000) << 32) + hz / 2) / hz);
}

/// The helpers; `wall_clock_hz` is the device's constant clock (caps), which glue.clock turns into nanoseconds.
pub fn ops(kit: *const gpu.Kit, wall_clock_hz: u64) !ops_mod.Ops {
    const p = params;
    return .{
        .to_f32 = try bind(kit, "glue.bf16_to_f32", p.Convert),
        .f16_to_f32 = try bind(kit, "glue.f16_to_f32", p.Convert),
        .add2_bf16 = try bind(kit, "glue.add2_bf16", p.Add2Bf16),
        .topk_i64 = try bind(kit, "aux.topk_i64", p.TopkI64),
        .topk_indices = try bind(kit, "aux.topk_indices", p.TopkIndices),
        .scatter = try bind(kit, "glue.scatter_rows", p.ScatterRows),
        .scatter_pair_f32 = try optional(kit, "glue.scatter_pair_f32", p.ScatterPairF32),
        .cand_fast = try bind(kit, "aux.cand_fast", p.CandFast),
        .iota_vis = try bind(kit, "aux.iota_vis", p.IotaVis),
        .l2_prefetch = try optional(kit, "glue.l2_prefetch", p.L2Prefetch), // the MALL prefetch (glue.hip)
        .block_max = try bind(kit, "aux.block_max", p.BlockMax),
        .pool_pick = try bind(kit, "aux.pool_pick", p.PoolPick),
        .apply_pool = try bind(kit, "aux.apply_pool", p.ApplyPool),
        .strided = try bind(kit, "glue.strided_copy", p.StridedCopy),
        .gather = try bind(kit, "glue.gather_rows", p.GatherRows),
        .copy16 = try bind(kit, "glue.copy_rows16", p.CopyRows16),
        .argmax_rows = try bind(kit, "glue.argmax_rows", p.ArgmaxRows),
        .head_argmax_local = try optional(kit, "glue.head_argmax_local", p.HeadLocal),
        .head_topk64_local = try optional(kit, "glue.head_topk64_local", p.HeadLocal),
        .dspark_conf = try bind(kit, "glue.dspark_conf", p.DsparkConf),
        .embed_init_int8row = try optional(kit, "glue.embed_init_int8row", p.EmbedInitInt8Row),
        .gpu_clock = try optional(kit, "glue.clock", p.Clock), // profiles only
        .clock_ns_q32 = nsPerTickQ32(wall_clock_hz),
    };
}

pub fn exact(kit: *const gpu.Kit) !exact_mod.Exact {
    const p = params;
    return .{
        .k_rms_norm = try bind(kit, "aux.rms_norm", p.RmsNorm),
        .k_compress2 = try bind(kit, "aux.compress2", p.Compress2),
        .k_rope = try bind(kit, "aux.rope", p.Rope),
        .k_bf16_scale = try bind(kit, "aux.bf16_scale", p.Bf16Scale),
    };
}

/// w-tri's kernels for the launches `which` names (TF_DS_AUX); the others stay null (Triton, or hipBLAS for the gates).
/// Each is the kit entry of its compiled shape (registry.json's spec: tri_aux.zig's constants).
pub fn aux(kit: *const gpu.Kit, which: tri_aux.Which) !tri_aux.Aux {
    const p = params;
    return .{
        .attn = if (which.attn) (try gpu.Kernel("aux.sparse_attn", p.AuxAttn).bind(kit, &aux_specs.attn)).f else null,
        .attn_rot_b128 = if (which.attn) try optionalSpec(kit, "aux.sparse_attn_rot_b128", p.AuxAttnRot1024, &aux_specs.attn) else null,
        .attn_merge = if (which.attn) try optional(kit, "aux.sparse_attn_merge", p.AuxAttnMerge) else null,
        .index = if (which.index) (try gpu.Kernel("aux.index_rows", p.AuxIndex).bind(kit, &aux_specs.index)).f else null,
        .index_kt = if (which.index) try optionalSpec(kit, "aux.index_rows_kt", p.AuxIndex, &aux_specs.index) else null,
        .index_st = if (which.index) try optionalSpec(kit, "aux.index_rows_st", p.AuxIndex, &aux_specs.index) else null,
        .index_pooled = if (which.index) try optionalSpec(kit, "aux.index_rows_pooled", p.AuxIndex, &aux_specs.index) else null,
        .index_dec = if (which.index) try optionalSpec(kit, "aux.index_dec", p.AuxIndexDec, &aux_specs.index) else null,
        .index_pack_k_i4 = if (which.index) try optionalSpec(kit, "aux.index_pack_k_i4", p.AuxIndexApprox, &aux_specs.index) else null,
        .index_pack_q_i4 = if (which.index) try optionalSpec(kit, "aux.index_pack_q_i4", p.AuxIndexApprox, &aux_specs.index) else null,
        .index_s1_iu4 = if (which.index) try optionalSpec(kit, "aux.index_s1_iu4", p.AuxIndexApprox, &aux_specs.index) else null,
        .index_s2_finish = if (which.index) try optionalSpec(kit, "aux.index_s2_finish", p.AuxIndexApprox, &aux_specs.topk_pruned) else null,
        .topk_pruned_f32 = if (which.index) try optionalSpec(kit, "aux.topk_pruned_f32", p.AuxTopkPruned, &aux_specs.topk_pruned) else null,
        .topk_sel = if (which.index) try optional(kit, "aux.topk_sel", p.AuxTopkSel) else null,
        .topk_finish = if (which.index) try optional(kit, "aux.topk_finish", p.AuxTopkSel) else null,
        .gather_tiles = if (which.index) try optional(kit, "aux.gather_tiles", p.AuxTopkSel) else null,
        .score_keys = if (which.index) try optional(kit, "aux.score_keys", p.AuxScoreKeys) else null,
        .hc_mix_c = if (which.hc) (try gpu.Kernel("aux.hc_mix_pf_c", p.AuxHcMixC).bind(kit, &aux_specs.hc)).f else null,
        .hc_mix_dec = if (which.hc) try optionalSpec(kit, "aux.hc_mix_dec", p.AuxHcMix, &aux_specs.hc) else null,
        .hc_finish_c = if (which.hc) (try gpu.Kernel("aux.hc_finish_c", p.AuxHcFinish).bind(kit, &aux_specs.hc)).f else null,
        .hc_finish_c_rot_q1 = if (which.hc) try optionalSpec(kit, "aux.hc_finish_c_rot_q1", p.AuxHcFinishRot, &aux_specs.hc) else null,
        .hc_finish_c_rot_q2 = if (which.hc) try optionalSpec(kit, "aux.hc_finish_c_rot_q2", p.AuxHcFinishRot, &aux_specs.hc) else null,
        .hc_finish_dec = if (which.hc) try optionalSpec(kit, "aux.hc_finish_dec", p.AuxHcFinish, &aux_specs.hc) else null,
        .hc_finish_dec_rot_q1 = if (which.hc) try optionalSpec(kit, "aux.hc_finish_dec_rot_q1", p.AuxHcFinishRot, &aux_specs.hc) else null,
        .hc_finish_dec_rot_q2 = if (which.hc) try optionalSpec(kit, "aux.hc_finish_dec_rot_q2", p.AuxHcFinishRot, &aux_specs.hc) else null,
        .hc_sinkhorn = if (which.hc) try optionalSpec(kit, "aux.hc_sinkhorn", p.AuxHcFinish, &aux_specs.hc) else null,
        .hc_post = if (which.hc) try optional(kit, "aux.hc_post", p.AuxHcPost) else null,
        .hc_collapse = if (which.hc) try optional(kit, "aux.hc_collapse", p.AuxHcCollapse) else null,
        .hc_tap = if (which.hc) try optional(kit, "aux.hc_tap", p.AuxHcCollapse) else null,
        .embed_init = if (which.hc) try optional(kit, "aux.embed_init", p.AuxEmbedInit) else null,
        .tri_rmsnorm = if (which.hc) try optional(kit, "aux.tri_rmsnorm", p.AuxTriRmsnorm) else null,
        .gather_compress2_rmsnorm = if (which.hc) try optional(kit, "aux.gather_compress2_rmsnorm", p.AuxGatherCompress2Rmsnorm) else null,
        .engram_gate = if (which.hc) try optionalSpec(kit, "aux.engram_gate", p.AuxEngramGate, &aux_specs.engram_gate) else null,
        .gate = if (which.gate) (try gpu.Kernel("aux.gate_logits", p.AuxGate).bind(kit, &aux_specs.gate)).f else null,
        .gate32 = if (which.idxw) (try gpu.Kernel("aux.gate_logits", p.AuxGate).bind(kit, &aux_specs.gate32)).f else null,
        .route = if (which.gate) try optional(kit, "aux.route", p.AuxRoute) else null,
        .rowmm_parts = if (which.gate) try optionalSpec(kit, "aux.rowmm_parts", p.AuxRowmmParts, &aux_specs.rowmm_w2) else null,
        .rowmm_parts_small = if (which.gate) try optionalSpec(kit, "aux.rowmm_parts", p.AuxRowmmParts, &aux_specs.rowmm_w4) else null,
        .rowmm2 = if (which.gate) try optional(kit, "aux.rowmm2", p.AuxRowmm2) else null,
        .rope = if (which.rope) (try gpu.Kernel("aux.rope_heads", p.AuxRopeHeads).bind(kit, &aux_specs.rope)).f else null,
        .kv_norm_rope = if (which.rope) try optional(kit, "aux.kv_norm_rope", p.AuxKvNormRope) else null,
        .rmsnorm_rope_fp4_store = if (which.rope) try optional(kit, "aux.rmsnorm_rope_fp4_store", p.AuxRmsnormRopeFp4Store) else null,
        .rope_fp4qd_p2 = if (which.rope) try optional(kit, "aux.rope_fp4qd_p2", p.AuxRopeFp4QdP2) else null,
        // a kit without it (an older one) drafts every stream greedily; bind Markov HIP kernels whenever
        // aux HIP is not globally forced to pure Triton (avoids silent fallback to spilling Triton `tri._bias`).
        .markov_race = try optional(kit, "aux.markov_race", p.AuxMarkovRace),
        .markov_bias = if (!std.meta.eql(which, tri_aux.Which.triton)) try optional(kit, "aux.markov_bias", p.AuxMarkovBias) else null,
        .markov_pack_i8 = if (!std.meta.eql(which, tri_aux.Which.triton)) try optional(kit, "aux.markov_pack_i8", p.AuxMarkovPackI8) else null,
        .markov_bias_i8 = if (!std.meta.eql(which, tri_aux.Which.triton)) try optional(kit, "aux.markov_bias_i8", p.AuxMarkovBiasI8) else null,
        .markov_fused_i8 = if (!std.meta.eql(which, tri_aux.Which.triton)) try optional(kit, "aux.markov_fused_i8", p.AuxMarkovFusedI8) else null,
        .markov_score = if (!std.meta.eql(which, tri_aux.Which.triton)) try optional(kit, "aux.markov_score", p.AuxMarkovScore) else null,
        .markov_finish = if (!std.meta.eql(which, tri_aux.Which.triton)) try optional(kit, "aux.markov_finish", p.AuxMarkovFinish) else null,
        .markov_pick = if (!std.meta.eql(which, tri_aux.Which.triton)) try optional(kit, "aux.markov_pick", p.AuxMarkovPick) else null,
    };
}

/// The aux kernels' registry specs.
const aux_specs = struct {
    const attn = [_]gpu.kit.SpecItem{ .{ .key = "heads", .value = tri_aux.attn_heads }, .{ .key = "hd", .value = tri_aux.attn_hd } };
    const index = [_]gpu.kit.SpecItem{ .{ .key = "heads", .value = tri_aux.index_heads }, .{ .key = "dim", .value = tri_aux.index_dim } };
    const topk_pruned = [_]gpu.kit.SpecItem{.{ .key = "bn", .value = tri_aux.topk_pruned_bn }};
    const hc = [_]gpu.kit.SpecItem{ .{ .key = "d", .value = tri_aux.hc_d }, .{ .key = "nb", .value = tri_aux.hc_nb } };
    const engram_gate = [_]gpu.kit.SpecItem{.{ .key = "d", .value = tri_aux.hc_d }};
    const gate = [_]gpu.kit.SpecItem{ .{ .key = "d", .value = tri_aux.gate_d }, .{ .key = "bn", .value = tri_aux.gate_bn } };
    const gate32 = [_]gpu.kit.SpecItem{ .{ .key = "d", .value = tri_aux.gate_d }, .{ .key = "bn", .value = tri_aux.gate32_ne } };
    const rowmm_w2 = [_]gpu.kit.SpecItem{ .{ .key = "ewg", .value = tri_aux.rowmm_ewg }, .{ .key = "epw", .value = tri_aux.rowmm_epw_w2 } };
    const rowmm_w4 = [_]gpu.kit.SpecItem{ .{ .key = "ewg", .value = tri_aux.rowmm_ewg }, .{ .key = "epw", .value = tri_aux.rowmm_epw_w4 } };
    const rope = [_]gpu.kit.SpecItem{};
};

test "the aux kernels' specs are registry.json's" {
    const reg = @embedFile("dsv41_registry");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const v = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), reg, .{});
    const want = [_]struct { []const u8, []const gpu.kit.SpecItem, i64 }{
        .{ "aux.sparse_attn", &aux_specs.attn, 256 }, .{ "aux.sparse_attn_rot_b128", &aux_specs.attn, 256 }, .{ "aux.sparse_attn_merge", &aux_specs.rope, tri_aux.attn_merge_block }, .{ "aux.index_rows", &aux_specs.index, 256 },
        .{ "aux.index_rows_kt", &aux_specs.index, 256 }, .{ "aux.index_rows_st", &aux_specs.index, 256 }, .{ "aux.index_rows_pooled", &aux_specs.index, 256 }, .{ "aux.index_dec", &aux_specs.index, 256 },
        .{ "aux.index_pack_k_i4", &aux_specs.index, 256 }, .{ "aux.index_pack_q_i4", &aux_specs.index, 256 }, .{ "aux.index_s1_iu4", &aux_specs.index, 512 }, .{ "aux.index_s2_finish", &aux_specs.topk_pruned, 512 },
        .{ "aux.topk_pruned_f32", &aux_specs.topk_pruned, tri_aux.topk_pruned_block },
        .{ "aux.topk_sel", &aux_specs.rope, tri_aux.topk_sel_block },
        .{ "aux.topk_finish", &aux_specs.rope, tri_aux.topk_sel_block },
        .{ "aux.gather_tiles", &aux_specs.rope, tri_aux.gather_tiles_block },
        .{ "aux.score_keys", &aux_specs.rope, tri_aux.score_keys_block },
        .{ "aux.hc_mix_pf_c", &aux_specs.hc, 256 },
        .{ "aux.hc_mix_dec", &aux_specs.hc, tri_aux.hc_dec_block }, .{ "aux.hc_finish_c", &aux_specs.hc, tri_aux.hc_finish_block },
        .{ "aux.hc_finish_c_rot_q1", &aux_specs.hc, tri_aux.hc_finish_block },
        .{ "aux.hc_finish_c_rot_q2", &aux_specs.hc, tri_aux.hc_finish_block },
        .{ "aux.hc_finish_dec", &aux_specs.hc, tri_aux.hc_finish_dec_block },
        .{ "aux.hc_finish_dec_rot_q1", &aux_specs.hc, tri_aux.hc_finish_dec_block },
        .{ "aux.hc_finish_dec_rot_q2", &aux_specs.hc, tri_aux.hc_finish_dec_block },
        .{ "aux.hc_sinkhorn", &aux_specs.hc, tri_aux.hc_sinkhorn_block },
        .{ "aux.hc_post", &aux_specs.rope, tri_aux.hc_vec_block },
        .{ "aux.hc_collapse", &aux_specs.rope, tri_aux.hc_vec_block },
        .{ "aux.hc_tap", &aux_specs.rope, tri_aux.hc_vec_block },
        .{ "aux.embed_init", &aux_specs.rope, tri_aux.hc_vec_block },
        .{ "aux.tri_rmsnorm", &aux_specs.rope, tri_aux.tri_rmsnorm_block },
        .{ "aux.gather_compress2_rmsnorm", &aux_specs.rope, tri_aux.tri_rmsnorm_block },
        .{ "aux.engram_gate", &aux_specs.engram_gate, tri_aux.engram_gate_block },
        .{ "aux.gate_logits", &aux_specs.gate, 256 }, .{ "aux.gate_logits", &aux_specs.gate32, tri_aux.gate32_block },
        .{ "aux.route", &aux_specs.rope, tri_aux.route_block },
        .{ "aux.rowmm_parts", &aux_specs.rowmm_w2, tri_aux.rowmm_block_w2 },
        .{ "aux.rowmm_parts", &aux_specs.rowmm_w4, tri_aux.rowmm_block_w4 },
        .{ "aux.rowmm2", &aux_specs.rope, tri_aux.rowmm2_block },
        .{ "aux.rope_heads", &aux_specs.rope, 256 },
        .{ "aux.kv_norm_rope", &aux_specs.rope, tri_aux.kv_norm_rope_block },
        .{ "aux.rmsnorm_rope_fp4_store", &aux_specs.rope, 256 },
        .{ "aux.rope_fp4qd_p2", &aux_specs.rope, 256 },
        .{ "aux.markov_race", &aux_specs.rope, tri_aux.markov_race_block },
        .{ "aux.markov_bias", &aux_specs.rope, tri_aux.markov_bias_block },
        .{ "aux.markov_pack_i8", &aux_specs.rope, tri_aux.markov_pack_i8_block },
        .{ "aux.markov_bias_i8", &aux_specs.rope, tri_aux.markov_bias_i8_block },
        .{ "aux.markov_fused_i8", &aux_specs.rope, tri_aux.markov_fused_i8_block },
        .{ "aux.markov_score", &aux_specs.rope, tri_aux.markov_score_block },
        .{ "aux.markov_finish", &aux_specs.rope, tri_aux.markov_finish_block },
        .{ "aux.markov_pick", &aux_specs.rope, tri_aux.markov_pick_block },
    };
    for (want) |w| {
        // exactly one entry of the id has this spec (aux.gate_logits has two builds), with the block the launch uses
        var found: usize = 0;
        for (v.object.get("sources").?.array.items) |src| for (src.object.get("kernels").?.array.items) |k| {
            if (!std.mem.eql(u8, k.object.get("id").?.string, w[0])) continue;
            const spec = k.object.get("spec");
            var same = (if (spec) |sp| sp.object.count() else 0) == w[1].len;
            for (w[1]) |item| {
                const got = if (spec) |sp| sp.object.get(item.key) else null;
                same = same and got != null and got.?.integer == item.value;
            }
            if (!same) continue;
            try std.testing.expectEqual(w[2], k.object.get("block").?.array.items[0].integer);
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}

test "a 99.81 MHz wall clock is 10.019 ns a tick in 32.32" {
    const q = nsPerTickQ32(99_810_000);
    // 1e9 / 99.81e6 = 10.01903617...
    try std.testing.expectEqual(@as(u64, 10), q >> 32);
    // rounded to nearest: within half a unit of 2^-32 ns (1.2e-11 relative)
    try std.testing.expectApproxEqRel(@as(f64, 1e9 / 99.81e6), @as(f64, @floatFromInt(q)) / 4294967296.0, 2e-11);
    // 100 MHz is exactly 10 ns
    try std.testing.expectEqual(@as(u64, 10) << 32, nsPerTickQ32(100_000_000));
}

/// The launches the packing tests saw, in order (a fake runtime accepts each one after launch.before records it).
const seen = struct {
    const Launch = struct { handle: usize, count: usize, offsets: [32]u16, sizes: [32]u16 };
    var launches: [16]Launch = undefined;
    var n: usize = 0;
};

fn record(f: gpu.Function, _: gpu.Config, args: *const gpu.Args) gpu.Error!void {
    const l = &seen.launches[seen.n];
    seen.n += 1;
    l.handle = @intFromPtr(f.handle);
    l.count = args.count;
    @memcpy(l.offsets[0..args.count], args.offsets[0..args.count]);
    @memcpy(l.sizes[0..args.count], args.sizes[0..args.count]);
}

fn accept(_: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, _: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
    return 0;
}

/// Launch `i` of the last call was `f`, packed exactly as `P` declares.
fn expectLaunch(i: usize, comptime P: type, f: gpu.Function) !void {
    const t = comptime gpu.kernelTable.table(P);
    const l = seen.launches[i];
    try std.testing.expectEqual(@intFromPtr(f.handle), l.handle);
    try std.testing.expectEqual(t.len, l.count);
    for (t, 0..) |q, j| {
        try std.testing.expectEqual(q.offset, l.offsets[j]);
        try std.testing.expectEqual(q.size, l.sizes[j]);
    }
}

/// One launcher call, which must have made exactly the launches `want` lists (function, parameter list) in order (the
/// call is evaluated as the argument, before this runs; the record starts empty for the next one).
fn expectPacked(launched: anytype, want: anytype) !void {
    defer seen.n = 0;
    try launched;
    try std.testing.expectEqual(want.len, seen.n);
    inline for (want, 0..) |w, i| try expectLaunch(i, w[1], w[0]);
}

var fake_driver: gpu.Driver = undefined;

/// A launcher's result without its value (hcMixPf returns the streams it posted).
fn dropValue(r: anytype) !void {
    _ = try r;
}

/// A function handle the fake runtime launches (distinct per call).
fn fake(next: *usize) gpu.Function {
    next.* += 0x10;
    return .{ .d = &fake_driver, .handle = @ptrFromInt(next.*) };
}

test "every launcher packs exactly the parameter list its kernel is bound with" {
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = record;
    fake_driver.api.hipModuleLaunchKernel = accept;
    var n: usize = 0x1000;
    const o: ops_mod.Ops = .{
        .to_f32 = fake(&n), .f16_to_f32 = fake(&n), .add2_bf16 = fake(&n), .topk_i64 = fake(&n), .topk_indices = fake(&n),
        .scatter = fake(&n), .scatter_pair_f32 = fake(&n), .cand_fast = fake(&n), .iota_vis = fake(&n), .l2_prefetch = fake(&n), .block_max = fake(&n),
        .pool_pick = fake(&n), .apply_pool = fake(&n), .strided = fake(&n), .gather = fake(&n),
        .copy16 = fake(&n), .argmax_rows = fake(&n), .head_argmax_local = fake(&n), .head_topk64_local = fake(&n), .dspark_conf = fake(&n), .embed_init_int8row = fake(&n), .gpu_clock = fake(&n), .clock_ns_q32 = 1,
    };
    const x: exact_mod.Exact = .{
        .k_rms_norm = fake(&n), .k_compress2 = fake(&n), .k_rope = fake(&n),
        .k_bf16_scale = fake(&n),
    };
    const s: gpu.Stream = .{ .d = &fake_driver, .handle = @ptrFromInt(0x20) };
    const p = params;
    try expectPacked(o.toF32(s, 16, 32, 100), .{.{ o.to_f32, p.Convert }});
    try expectPacked(o.f16ToF32(s, 16, 32, 100), .{.{ o.f16_to_f32, p.Convert }});
    try expectPacked(o.add2Bf16(s, 16, 32, 48, 100), .{.{ o.add2_bf16, p.Add2Bf16 }});
    try expectPacked(o.topkI64(s, 16, 4096, 2, 4096, 512, 32), .{.{ o.topk_i64, p.TopkI64 }});
    try expectPacked(o.topkIndices(s, 16, 4096, 2, 4096, 2048, 32, 48), .{.{ o.topk_indices, p.TopkIndices }});
    try expectPacked(o.scatterRows(s, 16, 1024, 32, 48, 1024, 1024, 4), .{.{ o.scatter, p.ScatterRows }});
    try expectPacked(o.scatterPairF32(s, 16, 32, 48, 64, 80, 512, 4), .{.{ o.scatter_pair_f32.?, p.ScatterPairF32 }});
    try expectPacked(o.candFast(s, 16, 4096, 32, 128, 32, 48, 64, 2), .{.{ o.cand_fast, p.CandFast }});
    try expectPacked(o.iotaVis(s, 16, 32, 64, 2), .{.{ o.iota_vis, p.IotaVis }});
    try expectPacked(o.blockMax(s, 16, 4096, 4096, 128, 32, 48, 64, 2), .{.{ o.block_max, p.BlockMax }});
    try expectPacked(o.poolPick(s, 16, 64, 32, 32, 8, 48, 64, 80, 2), .{.{ o.pool_pick, p.PoolPick }});
    try expectPacked(o.applyPool(s, 16, 4096, 4096, 128, 32, 64, 2), .{.{ o.apply_pool, p.ApplyPool }});
    try expectPacked(o.copyRows(s, 16, 1024, 32, 2048, 1024, 4), .{.{ o.copy16, p.CopyRows16 }});
    try expectPacked(o.copyRows(s, 16, 1000, 32, 2000, 1000, 4), .{.{ o.strided, p.StridedCopy }});
    try expectPacked(o.argmaxRows(s, 16, 129280, 129280, 2, 32), .{.{ o.argmax_rows, p.ArgmaxRows }});
    try expectPacked(o.headArgmaxLocal(s, 16, 64640, 64640, 0, 2, 32), .{.{ o.head_argmax_local.?, p.HeadLocal }});
    try expectPacked(o.headTopk64Local(s, 16, 64640, 64640, 64640, 4, 32), .{.{ o.head_topk64_local.?, p.HeadLocal }});
    try expectPacked(o.dsparkConf(s, 16, 32, 48, 64, 80, 5120, 256, 3, 4, 2, 129280), .{.{ o.dspark_conf.?, p.DsparkConf }});
    try expectPacked(o.embedInitInt8Row(s, 16, 32, 48, 64, 80, 4, 5120, 4), .{.{ o.embed_init_int8row.?, p.EmbedInitInt8Row }});
    try expectPacked(o.gpuClock(s, 16, 7, true, 512), .{.{ o.gpu_clock.?, p.Clock }});
    var pf_arg: ops_mod.Prefetch = .{};
    pf_arg.ptr[0] = 0x1000;
    pf_arg.bytes[0] = 4096;
    pf_arg.n = 1;
    try expectPacked(o.l2Prefetch(s, pf_arg), .{.{ o.l2_prefetch.?, p.L2Prefetch }});
    try expectPacked(o.gatherRows(s, 16, 100, 32, 48, 512, 4, 64), .{.{ o.gather, p.GatherRows }});
    try expectPacked(x.rmsNorm(s, 16, 5120, 32, 48, 5120, 4, 5120, 1e-6), .{.{ x.k_rms_norm, p.RmsNorm }});
    try expectPacked(x.compress2(s, 16, 32, 48, 4, 512), .{.{ x.k_compress2, p.Compress2 }});
    try expectPacked(x.rope(s, 16, 576, 512, 32, 48, 64, 4, 32, false), .{.{ x.k_rope, p.Rope }});
    try expectPacked(x.bf16Scale(s, 16, 32, 128, 0.0156), .{.{ x.k_bf16_scale, p.Bf16Scale }});

    // w-tri's kernels for Triton launches, through the Triton wrappers that hand them over (prompt-chunk shapes)
    const ax: tri_aux.Aux = .{ .attn = fake(&n), .attn_merge = fake(&n), .index = fake(&n), .index_kt = fake(&n), .index_st = fake(&n), .index_pooled = fake(&n), .index_dec = fake(&n), .topk_pruned_f32 = fake(&n), .topk_sel = fake(&n), .topk_finish = fake(&n), .gather_tiles = fake(&n), .score_keys = fake(&n), .hc_mix_c = fake(&n), .hc_mix_dec = fake(&n), .hc_finish_c = fake(&n), .hc_finish_dec = fake(&n), .hc_finish_dec_rot_q1 = fake(&n), .hc_finish_dec_rot_q2 = fake(&n), .hc_sinkhorn = fake(&n), .hc_post = fake(&n), .hc_collapse = fake(&n), .hc_tap = fake(&n), .embed_init = fake(&n), .tri_rmsnorm = fake(&n), .gather_compress2_rmsnorm = fake(&n), .engram_gate = fake(&n), .gate = fake(&n), .gate32 = fake(&n), .route = fake(&n), .rowmm_parts = fake(&n), .rowmm_parts_small = fake(&n), .rowmm2 = fake(&n), .rope = fake(&n), .kv_norm_rope = fake(&n), .rmsnorm_rope_fp4_store = fake(&n), .rope_fp4qd_p2 = fake(&n), .markov_race = fake(&n), .markov_bias = fake(&n), .markov_pack_i8 = fake(&n), .markov_bias_i8 = fake(&n), .markov_score = fake(&n), .markov_finish = fake(&n), .markov_pick = fake(&n) };
    const t: @import("tri.zig").Tri = .{ .stream = s, .aux = &ax };
    const attn = @import("tri_attn.zig");
    try expectPacked(attn.sparseAttn(t, .{ .q = 16, .out = 32, .rows = 2048, .h = 32, .hd = 512, .sink = 48, .wsrc = 64, .wsrc_rows = 2048, .wlo = 80, .ring = false, .comp = .{ .fp4 = .{ .codes = 96, .scales = 112 } }, .idx = 128, .n_idx = 512, .pos = 144, .scale = 0.044194173, .window = 128 }), .{.{ ax.attn.?, p.AuxAttn }});
    try expectPacked(attn.sparseAttn(t, .{ .q = 16, .out = 32, .rows = 4, .h = 32, .hd = 512, .sink = 48, .wsrc = 64, .wsrc_rows = 144, .wlo = 80, .ring = true, .pos = 144, .scale = 0.044194173, .window = 128, .parts = .{ .pm = 160, .pl = 176, .po = 192 } }), .{ .{ ax.attn.?, p.AuxAttn }, .{ ax.attn_merge.?, p.AuxAttnMerge } });
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, null, true, 112, false, 2048, 32, 128), .{.{ ax.index_kt.?, p.AuxIndex }});
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, null, false, null, false, 2048, 32, 128), .{.{ ax.index.?, p.AuxIndex }});
    try expectPacked(dropValue(@import("tri_index.zig").indexScorePooled(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 32768, 96, 112, 4096, 8, 256, 32, 128)), .{.{ ax.index_pooled.?, p.AuxIndex }});
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, 128, false, null, false, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(@import("tri_index.zig").indexKeys(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 128, .{ .mask = 144, .stride = 64 }, 128, 112, 512, 96, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(@import("tri_index.zig").indexKeysCand(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 65536, 144, 64, 64, 128, 128, 96, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(@import("tri_index.zig").indexScoreTmaxF32(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 65536, 96, 112, 64, 32, 128), .{.{ ax.index_st.?, p.AuxIndex }});
    try expectPacked(@import("tri_index.zig").topkSelectPrunedF32(t, 16, 65536, 32, 512, 48, 64, 64, 65536), .{.{ ax.topk_pruned_f32.?, p.AuxTopkPruned }});
    const no_topk: @import("tri_index.zig").TopK = .{ .top = 128, .run = struct {
        fn call(_: ?*anyopaque, _: @import("tri.zig").Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}
    }.call };
    try expectPacked(@import("tri_index.zig").topkSelect(t, 16, 4096, 512, 32, 48, no_topk, 4, 4096), .{.{ ax.topk_sel.?, p.AuxTopkSel }});
    try expectPacked(@import("tri_index.zig").topkSelect(t, 16, 8192, 512, 32, 48, no_topk, 4, 8192), .{.{ ax.topk_finish.?, p.AuxTopkSel }});
    try expectPacked(@import("tri_index.zig").gatherTiles(t, 16, 8192, 32, 48, 4, 8192, 512), .{.{ ax.gather_tiles.?, p.AuxTopkSel }});
    try expectPacked(@import("tri_index.zig").scoreKeys(t, 16, 32, 48, 4, 4096), .{.{ ax.score_keys.?, p.AuxScoreKeys }});
    try expectPacked(dropValue(@import("tri_hc.zig").hcPrePf(t, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, .{ .gathered = 192, .world = 2, .h_out = 208 }, 1024, 5120)), .{ .{ ax.hc_mix_c.?, p.AuxHcMixC }, .{ ax.hc_finish_c.?, p.AuxHcFinish } });
    try expectPacked(dropValue(@import("tri_hc.zig").hcPre2(t, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, .{ .gathered = 192, .world = 2, .h_out = 208 }, null, 4, 5120)), .{ .{ ax.hc_mix_dec.?, p.AuxHcMix }, .{ ax.hc_finish_dec.?, p.AuxHcFinish } });
    try expectPacked(dropValue(@import("tri_hc.zig").hcPre2Rot(t, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, .{ .gathered = 192, .world = 2, .h_out = 208 }, null, .{ .q2 = .{ .sign_in1 = 224, .act_i8_1 = 240, .act_scale_1 = 256, .sign_in2 = 272, .act_i8_2 = 288, .act_scale_2 = 304, .skip_out = true } }, 4, 5120)), .{ .{ ax.hc_mix_dec.?, p.AuxHcMix }, .{ ax.hc_finish_dec_rot_q2.?, p.AuxHcFinishRot } });
    try expectPacked(@import("tri_basic.zig").hcPre(t, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, 1024, 5120), .{ .{ ax.hc_mix_c.?, p.AuxHcMixC }, .{ ax.hc_finish_c.?, p.AuxHcFinish } });
    try expectPacked(@import("tri_basic.zig").hcPost(t, 16, 32, 48, 64, 80, 2, 16, 5120), .{.{ ax.hc_post.?, p.AuxHcPost }});
    try expectPacked(@import("tri_basic.zig").rmsnorm(t, 16, 1280, 32, 48, 1280, 1e-6, 4, 1280), .{.{ ax.tri_rmsnorm.?, p.AuxTriRmsnorm }});
    try expectPacked(dropValue(@import("tri_basic.zig").tryGatherCompress2Rmsnorm(t, 16, 32, 48, 64, 80, 96, 256, 1e-6, 4, 512)), .{.{ ax.gather_compress2_rmsnorm.?, p.AuxGatherCompress2Rmsnorm }});
    try expectPacked(@import("tri_basic.zig").embedInit(t, 16, 32, 48, 64, 4, 5120, 4), .{.{ ax.embed_init.?, p.AuxEmbedInit }});
    try expectPacked(@import("tri_basic.zig").tap(t, 16, 32, 5120, 4, 5120), .{.{ ax.hc_tap.?, p.AuxHcCollapse }});
    try expectPacked(@import("tri_basic.zig").collapseNorm(t, 16, 32, 48, 64, 1e-6, 4, 5120), .{.{ ax.hc_finish_dec.?, p.AuxHcFinish }});
    try expectPacked(dropValue(@import("tri_basic.zig").collapseNormRotQ1(t, 16, 32, 48, 64, 1e-6, 80, 96, 112, 128, true, 4, 5120)), .{.{ ax.hc_finish_dec_rot_q1.?, p.AuxHcFinishRot }});
    try expectPacked(@import("tri_basic.zig").collapse(t, 16, 32, 48, 4, 5120), .{.{ ax.hc_collapse.?, p.AuxHcCollapse }});
    // Pack D1 fused launcher: sparse_attn_rot_b128
    var ax_d = ax;
    ax_d.attn_rot_b128 = fake(&n);
    const t_d: @import("tri.zig").Tri = .{ .stream = s, .aux = &ax_d };
    try expectPacked(attn.sparseAttn(t_d, .{ .q = 16, .out = 32, .rows = 2048, .h = 32, .hd = 512, .sink = 48, .wsrc = 64, .wsrc_rows = 2048, .wlo = 80, .ring = false, .comp = .{ .fp4 = .{ .codes = 96, .scales = 112 } }, .idx = 128, .n_idx = 512, .pos = 144, .scale = 0.044194173, .window = 128, .rot1024 = .{ .cos_t = 160, .sin_t = 176, .sign_in = 192, .act_i8 = 208, .act_scale = 224, .act_sum = 240, .rd = 64 } }), .{.{ ax_d.attn_rot_b128.?, p.AuxAttnRot1024 }});
    try expectPacked(@import("tri_basic.zig").engramGate(t, 16, 32, 48, 64, 1e-6, 1024, 5120), .{.{ ax.engram_gate.?, p.AuxEngramGate }});
    const norm = @import("tri_norm.zig");
    try expectPacked(dropValue(norm.gateLogits(t, 16, 32, 48, 2048, 5120, 384)), .{ .{ ax.gate.?, p.AuxGate }, .{ ax.gate.?, p.AuxGate } });
    try expectPacked(dropValue(norm.gateLogits(t, 16, 32, 48, 2048, 5120, 32)), .{.{ ax.gate32.?, p.AuxGate }});
    try expectPacked(norm.route(t, 16, 20, 32, 6, 1.5, 384, 48, 64, 6, 384, 7), .{.{ ax.route.?, p.AuxRoute }});
    try expectPacked(dropValue(norm.rowmmGate(t, 16, 5120, 32, 48, 6, 5120, 384)), .{.{ ax.rowmm_parts.?, p.AuxRowmmParts }});
    try expectPacked(dropValue(norm.rowmmGate(t, 16, 5120, 32, 48, 5, 5120, 128)), .{.{ ax.rowmm_parts_small.?, p.AuxRowmmParts }});
    try expectPacked(norm.rowmm2(t, 16, 5120, 32, 48, 4, 5120, 32), .{.{ ax.rowmm2.?, p.AuxRowmm2 }});
    try expectPacked(norm.rowmmWts(t, 16, 5120, 32, 0.0156, 48, 4, 5120, 32), .{.{ ax.rowmm2.?, p.AuxRowmm2 }});
    try expectPacked(norm.ropeHeads(t, 16, 32, 48, 64, 64, false, 2048, 32, 512), .{.{ ax.rope.?, p.AuxRopeHeads }});
    try expectPacked(norm.kvNormRope(t, 16, 32, 48, 64, 80, 96, 144, 112, 1e-6, true, 64, 128, 4, 512), .{.{ ax.kv_norm_rope.?, p.AuxKvNormRope }});
    try expectPacked(dropValue(attn.tryRmsnormRopeFp4Store(t, 16, 128, 32, 48, 64, 80, 96, 112, 128, 1e-6, 4, 128, 64, 32, false, false)), .{.{ ax.rmsnorm_rope_fp4_store.?, p.AuxRmsnormRopeFp4Store }});
    try expectPacked(dropValue(attn.tryRopeFp4QdP2(t, 16, 32, 48, 64, 80, 4, 32, 128, 64)), .{.{ ax.rope_fp4qd_p2.?, p.AuxRopeFp4QdP2 }});
    const mk = @import("tri_markov.zig");
    try expectPacked(mk.race(t, ax.markov_race.?, .{ .lg = 16, .tok = 32, .slot = 48, .cache = 64, .stage = 80, .keys = 96, .send = 112, .l_row = 5 * 64640, .t_stride = 6, .c_row = 64640, .s_row = 64640, .n_rows = 4, .n_cols = 64640, .id0 = 64640, .step = 2 }), .{.{ ax.markov_race.?, p.AuxMarkovRace }});
    const mk_m: mk.Markov = .{ .head = 0x1000, .emb = 0x2000, .none = 0x3000, .slot = 0x3000, .cache = 0x4000, .world = 2, .rank_dim = 256, .split = true, .n_cols = 64640, .segs = 1, .seg0 = 0, .cols = 64640, .b_tiles = 253, .s_tiles = 64, .n_part = 64, .bp = 64 };
    try expectPacked(mk_m.bias(t, 16, 6, 48, 80, 64640, 4), .{.{ ax.markov_bias.?, p.AuxMarkovBias }});
    var mk_m_i8 = mk_m;
    try expectPacked(mk_m_i8.packI8(t, 0xb000, 0xc000), .{.{ ax.markov_pack_i8.?, p.AuxMarkovPackI8 }});
    try expectPacked(mk_m_i8.bias(t, 16, 6, 48, 80, 64640, 4), .{.{ ax.markov_bias_i8.?, p.AuxMarkovBiasI8 }});
    try expectPacked(dropValue(mk_m.localBest(t, 0x5000, 0x6000, 4, 4, 5, 0, .{ .pv = 0x7000, .pi = 0x8000, .send = 0x9000, .stage = 0xa000 })), .{ .{ ax.markov_bias.?, p.AuxMarkovBias }, .{ ax.markov_score.?, p.AuxMarkovScore }, .{ ax.markov_finish.?, p.AuxMarkovFinish } });
    try expectPacked(mk_m.pick(t, 0x9000, 2, 0x6000, 4, 4, 0), .{.{ ax.markov_pick.?, p.AuxMarkovPick }});

    // dense.hip, on dense BF16 shapes
    const dk: dense_mod.Kernels = .{
        .gemv = fake(&n), .swiglu = fake(&n), .gemv_bf16 = fake(&n),
        .gemm_wmma_128_f32 = fake(&n), .gemm_wmma_64_f32 = fake(&n),
        .gemm_wmma_128_bf16 = fake(&n), .gemm_wmma_64_bf16 = fake(&n),
    };
    const dl: @import("weights.zig").Linear = .{ .k = 4096, .n = 5120, .dense = 0x10000 };
    const dl_sh: @import("weights.zig").Linear = .{ .k = 5120, .n = 1152, .dense = 0x30000 };
    try expectPacked(dense_mod.gemv(&dk, s, dl, 0x1000, 4096, 0x2000, 5120, 6, true), .{.{ dk.gemv, p.DenseGemv }});
    try expectPacked(dense_mod.gemvBf16(&dk, s, dl, 0x1000, 4096, 0x2000, 5120, 6), .{.{ dk.gemv_bf16.?, p.DenseGemvBf16 }});
    var fake_blas: @import("blas.zig").Blas = undefined;
    try expectPacked(dense_mod.gemm(&dk, s, &fake_blas, dl, 0x1000, 4096, 0x2000, 5120, 256, false), .{.{ dk.gemm_wmma_128_f32.?, p.DenseGemmWmmaF32 }});
    try expectPacked(dense_mod.gemm(&dk, s, &fake_blas, dl_sh, 0x1000, 5120, 0x2000, 1152, 256, true), .{.{ dk.gemm_wmma_64_f32.?, p.DenseGemmWmmaF32 }});
    const prev_bf16_wmma = dense_mod.use_bf16_wmma;
    dense_mod.use_bf16_wmma = true;
    defer dense_mod.use_bf16_wmma = prev_bf16_wmma;
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, dl, 0x1000, 4096, 0x2000, 5120, 256, false, true), .{.{ dk.gemm_wmma_128_bf16.?, p.DenseGemmWmmaBf16 }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, dl_sh, 0x1000, 5120, 0x2000, 1152, 256, false, true), .{.{ dk.gemm_wmma_64_bf16.?, p.DenseGemmWmmaBf16 }});
    try expectPacked(dense_mod.swiglu(&dk, s, 0x1000, 0x2000, 1152, 0x3000, 1152, 6, 1152, 10.0), .{.{ dk.swiglu, p.DenseSwiglu }});
    // fitq2_moe.hip routed MoE
    const fk2: fitq_experts.Kernels = .{
        .rot_in = fake(&n), .rot_in_route = fake(&n), .dec_route = fake(&n), .pre_route = fake(&n),
        .gateup_dec = fake(&n), .down_dec = fake(&n), .gateup_pre = fake(&n), .gateup_pre128 = fake(&n),
        .down_pre = fake(&n), .down_pre_bf16 = fake(&n), .down_pre128 = fake(&n), .down_pre128_bf16 = fake(&n),
        .combine = fake(&n), .combine_add = fake(&n), .combine_bf16 = fake(&n),
    };
    const fsc_tp2: fitq_experts.Scratch = .{
        .cap = 128, .top_k = 6, .e_local = 384, .act_i8 = 0x200000, .act_scale = 0x210000, .act_sum = 0x220000,
        .mid = 0x230000, .down_out = 0x240000, .rows_token = 0x250000, .rows_expert = 0x260000, .slot_to_pos = 0x270000,
        .groups = 0x280000, .bounds = 0x290000, .counters = 0x2a0000,
    };
    const fex_fq2: @import("weights.zig").FitqExperts = .{
        .gu_streams = 0x100000, .gu_s_row = 0x110000, .gu_out_signs = 0x120000, .gu_sign_in = 0x130000,
        .down_streams = 0x140000, .down_s_row = 0x150000, .down_out_signs = 0x160000, .down_sign_in = 0x170000,
        .desc = 0x190000, .gu_sign_in_hash = 0x66,
        .expert_lo = 0, .e_local = 384, .d = 5120, .inter = 1152,
    };
    const F2 = p.Fitq2Moe;
    try expectPacked(fitq_experts.decode(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk2.rot_in_route.?, F2 }, .{ fk2.gateup_dec, F2 }, .{ fk2.down_dec, F2 }, .{ fk2.combine, F2 },
    });
    try expectPacked(fitq_experts.decodeFq2Prep(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk2.rot_in_route.?, F2 },
    });
    try expectPacked(fitq_experts.decodeFq2RunPrepped(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0, true), .{
        .{ fk2.gateup_dec, F2 }, .{ fk2.down_dec, F2 }, .{ fk2.combine_add.?, F2 },
    });
    var fk2_of16 = fk2;
    fk2_of16.combine_out_f16 = fake(&n);
    fk2_of16.combine_add_out_f16 = fake(&n);
    try expectPacked(fitq_experts.decodeFq2RunPreppedF16(&fk2_of16, s, fex_fq2, fsc_tp2, 0x5000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0, true), .{
        .{ fk2_of16.gateup_dec, F2 }, .{ fk2_of16.down_dec, F2 }, .{ fk2_of16.combine_add_out_f16.?, F2 },
    });
    try expectPacked(fitq_experts.decodeFq2RunPreppedF16(&fk2_of16, s, fex_fq2, fsc_tp2, 0x5000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0, false), .{
        .{ fk2_of16.gateup_dec, F2 }, .{ fk2_of16.down_dec, F2 }, .{ fk2_of16.combine_out_f16.?, F2 },
    });
    const saved_bf16 = fitq_experts.prefill_down_bf16;
    defer fitq_experts.prefill_down_bf16 = saved_bf16;
    fitq_experts.prefill_down_bf16 = false;
    try expectPacked(fitq_experts.prompt(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk2.rot_in, F2 }, .{ fk2.pre_route, F2 }, .{ fk2.gateup_pre, F2 }, .{ fk2.down_pre, F2 }, .{ fk2.combine, F2 },
    });
    fitq_experts.prefill_down_bf16 = true;
    try expectPacked(fitq_experts.prompt(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk2.rot_in, F2 }, .{ fk2.pre_route, F2 }, .{ fk2.gateup_pre, F2 }, .{ fk2.down_pre_bf16.?, F2 }, .{ fk2.combine_bf16.?, F2 },
    });
    const saved_bm128 = fitq_experts.prefill_bm128_min_rows;
    defer fitq_experts.prefill_bm128_min_rows = saved_bm128;
    fitq_experts.prefill_bm128_min_rows = 64;
    fitq_experts.prefill_down_bf16 = false;
    try expectPacked(fitq_experts.prompt(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk2.rot_in, F2 }, .{ fk2.pre_route, F2 }, .{ fk2.gateup_pre128.?, F2 }, .{ fk2.gateup_pre, F2 }, .{ fk2.down_pre128.?, F2 }, .{ fk2.down_pre, F2 }, .{ fk2.combine, F2 },
    });
    fitq_experts.prefill_down_bf16 = true;
    try expectPacked(fitq_experts.prompt(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk2.rot_in, F2 }, .{ fk2.pre_route, F2 }, .{ fk2.gateup_pre128.?, F2 }, .{ fk2.gateup_pre, F2 }, .{ fk2.down_pre128_bf16.?, F2 }, .{ fk2.down_pre_bf16.?, F2 }, .{ fk2.combine_bf16.?, F2 },
    });
    // fitq2_linear.hip: Pure FITQ 2.0 Block-128 linears & head
    const flk: fitq_linear.Kernels = .{
        .fq2_rot_q_b128 = fake(&n), .fq2_rot_q2_b128 = fake(&n), .fq2_rmsnorm_rot_q_b128 = fake(&n),
        .fq2_woa_rot_q_b128 = fake(&n), .fq2_woa_rot_q_b128_rope = fake(&n), .fq2_attn_merge_rope_rot_b128 = fake(&n),
        .fq2_dec_fq3p5_f32 = fake(&n), .fq2_dec_fq3p5_bf16 = fake(&n), .fq2_pre_fq3p5_f32 = fake(&n), .fq2_pre_fq3p5_bf16 = fake(&n),
        .fq2_dec_fq4_f32 = fake(&n), .fq2_dec_fq4_bf16 = fake(&n), .fq2_pre_fq4_f32 = fake(&n), .fq2_pre_fq4_bf16 = fake(&n),
        .fq2_dec_fq5_f32 = fake(&n), .fq2_dec_fq5_bf16 = fake(&n), .fq2_pre_fq5_f32 = fake(&n), .fq2_pre_fq5_bf16 = fake(&n),
        .fq2_dec_fq5p5_f32 = fake(&n), .fq2_dec_fq5p5_bf16 = fake(&n), .fq2_pre_fq5p5_f32 = fake(&n), .fq2_pre_fq5p5_bf16 = fake(&n),
        .fq2_dec_fq6_f32 = fake(&n), .fq2_dec_fq6_bf16 = fake(&n), .fq2_pre_fq6_f32 = fake(&n), .fq2_pre_fq6_bf16 = fake(&n),
        .fq2_dec_plain8_f32 = fake(&n), .fq2_dec_plain8_bf16 = fake(&n), .fq2_pre_plain8_f32 = fake(&n), .fq2_pre_plain8_bf16 = fake(&n), .fq2_pre_plain8_pair2_bf16 = fake(&n),
        .fq2_dec_fq3p5_bf16_rope = fake(&n), .fq2_pre_fq3p5_bf16_rope = fake(&n),
        .fq2_dec_fq4_bf16_rope = fake(&n), .fq2_pre_fq4_bf16_rope = fake(&n),
        .fq2_dec_fq5p5_bf16_rope = fake(&n), .fq2_pre_fq5p5_bf16_rope = fake(&n),
        .fq2_dec_fq6_bf16_rope = fake(&n), .fq2_pre_fq6_bf16_rope = fake(&n),
        .fq2_dec_plain8_bf16_rope = fake(&n), .fq2_pre_plain8_bf16_rope = fake(&n),
        .fq2_woa_dec_fq3p5_bf16 = fake(&n), .fq2_woa_pre_fq3p5_bf16 = fake(&n),
        .fq2_woa_dec_fq4_bf16 = fake(&n), .fq2_woa_dec_fq4_rot_q_b128 = fake(&n), .fq2_woa_pre_fq4_bf16 = fake(&n),
        .fq2_woa_dec_plain8_bf16 = fake(&n), .fq2_woa_dec_plain8_rot_q_b128 = fake(&n), .fq2_woa_pre_plain8_bf16 = fake(&n),
        .fq2_head_fq4_f32 = fake(&n), .fq2_head_fq5_f32 = fake(&n), .fq2_head_fq6_f32 = fake(&n), .fq2_head_plain8_f32 = fake(&n), .fq2_head_plain8_m32_f32 = fake(&n), .fq2_head_plain4_f32 = fake(&n), .fq2_head_plain4_m32_f32 = fake(&n), .fq2_pack_plain8_to_plain4 = fake(&n),
        .fq2_dec_small2_fq4 = fake(&n), .fq2_dec_small2_fq5 = fake(&n), .fq2_dec_small2_plain8 = fake(&n),
        .fq2_dec_small2_unrot2_fq4 = fake(&n), .fq2_dec_small2_unrot2_fq5 = fake(&n), .fq2_dec_small2_unrot2_plain8 = fake(&n),
        .fq2_dec_small2_swiglu_rot_q_fq4 = fake(&n),
        .fq2_unrot2_bf16 = fake(&n), .fq2_unrot_swiglu_rot_q_b128 = fake(&n),
        .fq2_pre128_fq3p5_f32 = fake(&n), .fq2_pre128_fq3p5_bf16 = fake(&n),
        .fq2_pre128_fq4_f32 = fake(&n), .fq2_pre128_fq4_bf16 = fake(&n),
        .fq2_pre128_fq5_f32 = fake(&n), .fq2_pre128_fq5_bf16 = fake(&n),
        .fq2_pre128_fq5p5_f32 = fake(&n), .fq2_pre128_fq5p5_bf16 = fake(&n),
        .fq2_pre128_fq6_f32 = fake(&n), .fq2_pre128_fq6_bf16 = fake(&n),
        .fq2_pre128_plain8_f32 = fake(&n), .fq2_pre128_plain8_bf16 = fake(&n), .fq2_pre128_plain8_pair2_bf16 = fake(&n),
        .fq2_pre128_plain8_add_bf16 = fake(&n),
        .fq2_pre128_fq3p5_bf16_rope = fake(&n), .fq2_pre128_fq4_bf16_rope = fake(&n),
        .fq2_pre128_fq5p5_bf16_rope = fake(&n),
        .fq2_pre128_fq6_bf16_rope = fake(&n),
        .fq2_pre128_plain8_bf16_rope = fake(&n),
        .fq2_woa_pre128_fq3p5_bf16 = fake(&n), .fq2_woa_pre128_fq4_bf16 = fake(&n),
        .fq2_woa_pre128_plain8_bf16 = fake(&n),
        .fq2_woa_pre128_fq3p5_rot_q_b128 = fake(&n), .fq2_woa_pre128_fq4_rot_q_b128 = fake(&n),
        .fq2_woa_pre128_plain8_rot_q_b128 = fake(&n),
        .fq2_shared_swiglu_rot_q_pre128_fq4 = fake(&n),
    };
    const flsc: fitq_linear.Scratch = .{ .cap = 128, .x_rot_cap = 64, .act_i8 = 0x300000, .act_scale = 0x310000, .act_sum = 0x320000, .x_rot = 0x330000 };
    var flsc_512 = flsc;
    flsc_512.cap = 512;
    const fq2_wob: weights.Linear = .{ .k = 4096, .n = 5120, .fitq = .{ .kind = .fq3p5_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x11, .rot_in = 128, .rot_out = 128, .unit = 0.145, .c_shift = 21.0, .stream_bytes = 9175040 } };
    const fq2_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .fq4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x22, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 10485760 } };
    const fq2_wqa: weights.Linear = .{ .k = 5120, .n = 1280, .fitq = .{ .kind = .fq5_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x33, .rot_in = 128, .rot_out = 128, .unit = 0.033, .c_shift = -13.5, .stream_bytes = 4096000 } };
    const fq2_woa_one: weights.Linear = .{ .k = 4096, .n = 1024, .fitq = .{ .kind = .fq4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x44, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 2097152 } };
    const fq2_woa = [_]weights.Linear{ fq2_woa_one, fq2_woa_one, fq2_woa_one, fq2_woa_one };
    const fq2_head: weights.Linear = .{ .k = 5120, .n = 64640, .fitq = .{ .kind = .fq6_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0, .sign_in = 0x4000, .sign_in_hash = 0x55, .rot_in = 128, .rot_out = 1, .unit = 0.0355, .c_shift = -8.0, .stream_bytes = 248217600 } };
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc, 0x1000, 4096, 0x2000, 5120, 4, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_dec_fq3p5_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc, 0x1000, 4096, 0x2000, 5120, 64, false, true), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wqa, flsc, 0x1000, 5120, 0x2000, 1280, 4, true, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_dec_fq5_bf16.?, p.FitqLinDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wqa, flsc, 0x1000, 5120, 0x2000, 1280, 64, true, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre_fq5_bf16.?, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.rmsnormRot256(&flk, s, fq2_wqb, flsc, 0x1000, 1280, 0x2000, 0x3000, 1280, 1e-6, 4), .{.{ flk.fq2_rmsnorm_rot_q_b128.?, p.FitqRmsnormRotQ256 }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk.fq2_dec_fq4_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 64), .{.{ flk.fq2_pre_fq4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.woa(&flk, s, &fq2_woa, flsc, 0x1000, 16384, 0x2000, 4096, 4), .{ .{ flk.fq2_woa_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_woa_dec_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fq2_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 64), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaFromAttnParts(&flk, s, &fq2_woa, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 4096, 4), .{ .{ flk.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk.fq2_woa_dec_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaWobDecFromAttnParts(&flk, s, &fq2_woa, fq2_wob, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 0x9000, 5120, 4), .{ .{ flk.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk.fq2_woa_dec_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_dec_fq3p5_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.woaWobDecFromAttnParts(&flk, s, &fq2_woa, fq2_wob, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 0x9000, 5120, 20), .{ .{ flk.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk.fq2_woa_pre128_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_head, flsc, 0x1000, 5120, 0x2000, 64640, 4, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_head_fq6_f32.?, p.FitqLinDecT4F32 } });
    // Wide long-prefill (BM=128 exact Block-128) + fused sharedSwigluPreFused packing checks
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc, 0x1000, 4096, 0x2000, 5120, 128, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc_512, 0x1000, 4096, 0x2000, 5120, 512, false, true), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk.fq2_pre128_fq4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc_512, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 512), .{.{ flk.fq2_pre128_fq4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    const fq2_sh_w1: weights.Linear = .{ .k = 5120, .n = 1152, .fitq = .{ .kind = .fq4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x66, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 2949120 } };
    const fq2_sh_w2: weights.Linear = .{ .k = 1152, .n = 5120, .fitq = .{ .kind = .fq5_b128, .streams = 0x5000, .s_row = 0x6000, .out_signs = 0x7000, .sign_in = 0x8000, .sign_in_hash = 0x77, .rot_in = 128, .rot_out = 128, .unit = 0.033, .c_shift = -13.5, .stream_bytes = 3686400 } };
    try expectPacked(fitq_linear.sharedSwigluPreFused(&flk, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2, flsc_512, 0x9000, 0xa000, 0x1000, 5120, 0x2000, 5120, 512, 10.0), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_shared_swiglu_rot_q_pre128_fq4.?, p.Fitq2SharedSwigluPre128 }, .{ flk.fq2_pre128_fq5_f32.?, p.FitqLinPreT4F32 } });
    // Wide wo_a (BM=128) + fused wo_a -> wo_b rot_q_b128 packing checks
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fq2_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 128), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fq2_woa, flsc_512, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 512), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaWobPreFused(&flk, s, &fq2_woa, fq2_wob, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, false, 0x600000, 0x700000, 5120, 128), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.woaWobPreFused(&flk, s, &fq2_woa, fq2_wob, flsc_512, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, false, 0x600000, 0x700000, 5120, 512), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });

    const fq2_5p5_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .fq5p5_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x88, .rot_in = 128, .rot_out = 128, .unit = 0.03854, .c_shift = -30.5, .stream_bytes = 14417920 } };
    const fq2_6_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .fq6_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x89, .rot_in = 128, .rot_out = 128, .unit = 0.0355, .c_shift = -8.0, .stream_bytes = 15728640 } };
    const fq2_p8_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8a, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 20971520 } };
    const fq2_p8_wob: weights.Linear = .{ .k = 4096, .n = 5120, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8b, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 20971520 } };
    const fq2_p8_woa_one: weights.Linear = .{ .k = 4096, .n = 1024, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8c, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 4194304 } };
    const fq2_p8_woa = [_]weights.Linear{ fq2_p8_woa_one, fq2_p8_woa_one, fq2_p8_woa_one, fq2_p8_woa_one };
    const fq2_p8_head: weights.Linear = .{ .k = 5120, .n = 64640, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0, .sign_in = 0x4000, .sign_in_hash = 0x8d, .rot_in = 128, .rot_out = 1, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 330956800 } };

    try expectPacked(fitq_linear.linear(&flk, s, fq2_5p5_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 4, true, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_dec_fq5p5_bf16.?, p.FitqLinDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_5p5_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 128, true, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre128_fq5p5_bf16.?, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_5p5_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk.fq2_dec_fq5p5_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_5p5_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk.fq2_pre128_fq5p5_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_6_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk.fq2_dec_fq6_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_6_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk.fq2_pre128_fq6_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_p8_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk.fq2_dec_plain8_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_p8_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk.fq2_pre128_plain8_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linear(&flk, s, fq2_p8_wob, flsc, 0x1000, 4096, 0x2000, 5120, 4, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_dec_plain8_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_p8_wob, flsc, 0x1000, 4096, 0x2000, 5120, 128, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre128_plain8_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.woaFromAttnParts(&flk, s, &fq2_p8_woa, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 4096, 4), .{ .{ flk.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk.fq2_woa_dec_plain8_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaWobDecFromAttnParts(&flk, s, &fq2_p8_woa, fq2_p8_wob, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 0x9000, 5120, 4), .{ .{ flk.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk.fq2_woa_dec_plain8_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_dec_plain8_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fq2_p8_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 128), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_plain8_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaWobPreFused(&flk, s, &fq2_p8_woa, fq2_p8_wob, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, false, 0x600000, 0x700000, 5120, 128), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_plain8_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre128_plain8_f32.?, p.FitqLinPreT4F32 } });
    const fq2_p8_eng: weights.Linear = .{ .k = 3072, .n = 12800, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8e, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 39321600 } };
    try expectPacked(fitq_linear.gemmAddBf16(&flk, s, fq2_p8_eng, flsc, 0x1000, 3072, 0x2000, 0x3000, 12800, 128), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre128_plain8_add_bf16.?, p.FitqLinPreAddBf16 } });
    try expectPacked(fitq_linear.gemmAddBf16(&flk, s, fq2_p8_eng, flsc_512, 0x1000, 3072, 0x2000, 0x3000, 12800, 512), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre128_plain8_add_bf16.?, p.FitqLinPreAddBf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_p8_head, flsc, 0x1000, 5120, 0x2000, 64640, 4, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_head_plain8_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_p8_head, flsc, 0x1000, 5120, 0x2000, 64640, 20, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_head_plain8_m32_f32.?, p.FitqLinDecT4F32 } });
    const fq2_p4_head: weights.Linear = .{ .k = 5120, .n = 64640, .fitq = .{ .kind = .plain4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0, .sign_in = 0x4000, .sign_in_hash = 0x8d, .rot_in = 128, .rot_out = 1, .unit = 1.0, .c_shift = 7.5, .stream_bytes = 165478400 } };
    try expectPacked(fitq_linear.linear(&flk, s, fq2_p4_head, flsc, 0x1000, 5120, 0x2000, 64640, 4, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_head_plain4_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_p4_head, flsc, 0x1000, 5120, 0x2000, 64640, 20, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_head_plain4_m32_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.packPlain8ToPlain4(&flk, s, 0x1000, 0x2000, 0x3000, 0x4000, 64640, 5120), .{.{ flk.fq2_pack_plain8_to_plain4.?, p.Fitq2PackPlain8To4 }});
    const fq2_p8_wqa: weights.Linear = .{ .k = 5120, .n = 1280, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x91, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 6553600 } };
    const fq2_p8_wkv: weights.Linear = .{ .k = 5120, .n = 512, .fitq = .{ .kind = .plain8_b128, .streams = 0x5000, .s_row = 0x6000, .out_signs = 0x7000, .sign_in = 0x8000, .sign_in_hash = 0x92, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 2621440 } };
    try expectPacked(fitq_linear.pairSmallBf16(&flk, s, fq2_p8_wqa, fq2_p8_wkv, flsc, 0x1000, 5120, 0x2000, 1280, 0x3000, 512, 6), .{ .{ flk.fq2_rot_q2_b128.?, p.FitqRotQ2 }, .{ flk.fq2_dec_small2_plain8.?, p.Fitq2DecSmall2Plain8 }, .{ flk.fq2_unrot2_bf16.?, p.Fitq2Unrot2Bf16 } });
    try expectPacked(fitq_linear.pairPrePlain8Bf16PreRotated(&flk, s, fq2_p8_wqa, fq2_p8_wkv, flsc, flsc, 0x2000, 1280, 0x3000, 512, 48), .{.{ flk.fq2_pre_plain8_pair2_bf16.?, p.FitqLinPrePairPlain8Bf16 }});
    try expectPacked(fitq_linear.pairPrePlain8Bf16PreRotated(&flk, s, fq2_p8_wqa, fq2_p8_wkv, flsc, flsc, 0x2000, 1280, 0x3000, 512, 128), .{.{ flk.fq2_pre128_plain8_pair2_bf16.?, p.FitqLinPrePairPlain8Bf16 }});
    // Wave 6B single-launch fused small2+unrot2 (plain8/fq4/fq5), small2+swiglu (fq4, R<=8), and route_dec_fused
    var flsc_fused = flsc;
    flsc_fused.done_cnt = 0x340000;
    try expectPacked(fitq_linear.pairSmallBf16PreRotated(&flk, s, fq2_p8_wqa, fq2_p8_wkv, flsc_fused, flsc_fused, 0x2000, 1280, 0x3000, 512, 6), .{.{ flk.fq2_dec_small2_unrot2_plain8.?, p.Fitq2DecSmall2Unrot2Plain8 }});
    const fq2_sh_w1_pair: weights.Linear = .{ .k = 5120, .n = 1152, .fitq = .{ .kind = .fq4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x66, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 2949120 } };
    try expectPacked(fitq_linear.pairSmallBf16PreRotated(&flk, s, fq2_sh_w1_pair, fq2_sh_w1_pair, flsc_fused, flsc_fused, 0x2000, 1152, 0x3000, 1152, 4), .{.{ flk.fq2_dec_small2_unrot2_fq4.?, p.Fitq2DecSmall2Unrot2 }});
    try expectPacked(fitq_linear.pairSmallBf16PreRotated(&flk, s, fq2_wqa, fq2_wqa, flsc_fused, flsc_fused, 0x2000, 1280, 0x3000, 1280, 4), .{.{ flk.fq2_dec_small2_unrot2_fq5.?, p.Fitq2DecSmall2Unrot2 }});

    const fq2_sh_w2_4: weights.Linear = .{ .k = 1152, .n = 5120, .fitq = .{ .kind = .fq4_b128, .streams = 0x5000, .s_row = 0x6000, .out_signs = 0x7000, .sign_in = 0x8000, .sign_in_hash = 0x78, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 2949120 } };
    try expectPacked(fitq_linear.sharedSwigluFusedWithIn(&flk, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2_4, flsc, .{ .act_i8 = 0xa000, .act_scale = 0xb000, .act_sum = 0xc000 }, 0x2000, 5120, 4, 10.0, false), .{ .{ flk.fq2_dec_small2_fq4.?, p.Fitq2DecSmall2 }, .{ flk.fq2_unrot_swiglu_rot_q_b128.?, p.Fitq2UnrotSwigluRotQ }, .{ flk.fq2_dec_fq4_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.sharedSwigluFusedWithIn(&flk, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2_4, flsc_fused, .{ .act_i8 = 0xa000, .act_scale = 0xb000, .act_sum = 0xc000 }, 0x2000, 5120, 4, 10.0, false), .{ .{ flk.fq2_dec_small2_swiglu_rot_q_fq4.?, p.Fitq2DecSmall2SwigluFq4 }, .{ flk.fq2_dec_fq4_f32.?, p.FitqLinDecT4F32 } });
    var fk2_rt = fk2;
    fk2_rt.route_dec_fused = fake(&n);
    try expectPacked(fitq_experts.routeDecFused(&fk2_rt, s, .{ .src = 16, .bias = 32, .pick = 0x2000, .wts = 0x3000, .scale = 1.5, .shared_id = 384, .ne = 384, .topk = 6, .slots = 7, .kc = 20, .rows = 4 }, fex_fq2, fsc_tp2, 0x1000, 5120, 0x4000, 5120, 10.0), .{.{ fk2_rt.route_dec_fused.?, p.Fitq2RouteDecFused }});
    const fq2_sh_w1_5: weights.Linear = .{ .k = 5120, .n = 1152, .fitq = .{ .kind = .fq5_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x67, .rot_in = 128, .rot_out = 128, .unit = 0.033, .c_shift = -13.5, .stream_bytes = 3686400 } };
    try expectPacked(fitq_linear.sharedSwigluFusedWithIn(&flk, s, fq2_sh_w1_5, fq2_sh_w1_5, fq2_sh_w2, flsc, .{ .act_i8 = 0xa000, .act_scale = 0xb000, .act_sum = 0xc000 }, 0x2000, 5120, 4, 10.0, false), .{ .{ flk.fq2_dec_small2_fq5.?, p.Fitq2DecSmall2 }, .{ flk.fq2_unrot_swiglu_rot_q_b128.?, p.Fitq2UnrotSwigluRotQ }, .{ flk.fq2_dec_fq5_f32.?, p.FitqLinDecT4F32 } });
    // Phase 1 M<=32 decode & fused Markov/MoE fq2-only packing checks
    var flk_m32 = flk;
    flk_m32.fq2_dec_m32_fq4_f32 = fake(&n);
    flk_m32.fq2_dec_m32_fq4_f16 = fake(&n);
    flk_m32.fq2_dec_fq4_f16 = fake(&n);
    flk_m32.fq2_dec_m32_fq4_bf16_rope = fake(&n);
    flk_m32.fq2_woa_dec_m32_fq4_rot_q_b128 = fake(&n);
    flk_m32.fq2_dec_small2_m32_fq4 = fake(&n);
    try expectPacked(fitq_linear.linearPreRotatedOut(&flk_m32, s, fq2_sh_w2_4, flsc, 0x2000, 5120, 16, .f16, false), .{.{ flk_m32.fq2_dec_fq4_f16.?, p.FitqLinDecT4Bf16 }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk_m32, s, fq2_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 20), .{.{ flk_m32.fq2_dec_m32_fq4_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.sharedSwigluFusedWithIn(&flk_m32, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2_4, flsc, .{ .act_i8 = 0xa000, .act_scale = 0xb000, .act_sum = 0xc000 }, 0x2000, 5120, 20, 10.0, false), .{ .{ flk_m32.fq2_dec_small2_m32_fq4.?, p.Fitq2DecSmall2 }, .{ flk_m32.fq2_unrot_swiglu_rot_q_b128.?, p.Fitq2UnrotSwigluRotQ }, .{ flk_m32.fq2_dec_m32_fq4_f32.?, p.FitqLinDecT4F32 } });
    var fq2_wob_4 = fq2_sh_w2_4;
    fq2_wob_4.k = 4096;
    try expectPacked(fitq_linear.woaWobDecFromAttnParts(&flk_m32, s, &fq2_woa, fq2_wob_4, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 0x9000, 5120, 20), .{ .{ flk_m32.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk_m32.fq2_woa_dec_m32_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk_m32.fq2_dec_m32_fq4_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.woaWobDecFromAttnPartsOut(&flk_m32, s, &fq2_woa, fq2_wob_4, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 4, 64, 0x8000, 0x9000, 5120, 20, .f16), .{ .{ flk_m32.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk_m32.fq2_woa_dec_m32_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk_m32.fq2_dec_m32_fq4_f16.?, p.FitqLinDecT4Bf16 } });
    var fk2_fq2 = fk2;
    fk2_fq2.gateup_dec_fq2 = fake(&n);
    fk2_fq2.down_dec_fq2 = fake(&n);
    var fex_all_fq2 = fex_fq2;
    fex_all_fq2.all_fq2 = true;
    try expectPacked(fitq_experts.decode(&fk2_fq2, s, fex_all_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk2_fq2.rot_in_route.?, F2 }, .{ fk2_fq2.gateup_dec_fq2.?, F2 }, .{ fk2_fq2.down_dec_fq2.?, F2 }, .{ fk2_fq2.combine, F2 },
    });
    var ax_mk = ax;
    ax_mk.markov_fused_i8 = fake(&n);
    const t_mk: @import("tri.zig").Tri = .{ .stream = s, .aux = &ax_mk };
    try expectPacked(dropValue(mk_m_i8.localBest(t_mk, 0x5000, 0x6000, 4, 4, 5, 0, .{ .pv = 0x7000, .pi = 0x8000, .send = 0x9000, .stage = 0xa000 })), .{ .{ ax_mk.markov_fused_i8.?, p.AuxMarkovFusedI8 }, .{ ax_mk.markov_finish.?, p.AuxMarkovFinish } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_6_wqb, flsc_512, 0x1000, 1280, 0x2000, 16384, 256, false, false), .{ .{ flk.fq2_rot_q_b128, p.FitqRotQ }, .{ flk.fq2_pre128_fq6_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.sharedSwigluPreW13WithIn(&flk, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2_4, .{ .act_i8 = 0xa000, .act_scale = 0xb000, .act_sum = 0xc000 }, 0x9000, 0xa000, 128, 10.0), .{.{ flk.fq2_shared_swiglu_rot_q_pre128_fq4.?, p.Fitq2SharedSwigluPre128 }});
    try expectPacked(fitq_linear.sharedSwigluPreW2Finish(&flk, s, fq2_sh_w1, fq2_sh_w2_4, flsc, 0x9000, 0xa000, 0x2000, 5120, 128, true), .{.{ flk.fq2_pre128_fq4_f32.?, p.FitqLinPreT4F32 }});

    // vision.hip, on a 1920x1080 picture's shapes (8418 patches, 968 cells) through vit_hip.zig's launchers
    const vk: vit_hip.Kernels = .{ .linear = fake(&n), .rms_norm = fake(&n), .attention = fake(&n), .rope = fake(&n), .add = fake(&n), .silu_mul = fake(&n), .gelu = fake(&n), .unfold = fake(&n), .span = fake(&n) };
    const vp = vit_hip.params;
    try expectPacked(vit_hip.linear(&vk, s, 0x1000, 0x2000, 0x3000, 0x4000, 8418, 3072, 1024), .{.{ vk.linear, vp.Linear }});
    try expectPacked(vit_hip.linearAdd(&vk, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 8418, 1024, 1024), .{ .{ vk.linear, vp.Linear }, .{ vk.add, vp.Add } });
    var vkw = vk;
    vkw.linear_wmma = fake(&n);
    vkw.linear_add_wmma = fake(&n);
    vkw.attention_wmma = fake(&n);
    try expectPacked(vit_hip.linear(&vkw, s, 0x1000, 0x2000, 0x3000, 0x4000, 8418, 3072, 1024), .{.{ vkw.linear_wmma.?, vp.Linear }});
    try expectPacked(vit_hip.linearAdd(&vkw, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 8418, 1024, 1024), .{.{ vkw.linear_add_wmma.?, vp.Linear }});
    try expectPacked(vit_hip.attention(&vkw, s, 0x1000, 0x2000, 8418), .{.{ vkw.attention_wmma.?, vp.Attention }});
    try expectPacked(vit_hip.rmsNorm(&vk, s, 0x1000, 0x2000, 0x3000, 8418), .{.{ vk.rms_norm, vp.RmsNorm }});
    try expectPacked(vit_hip.add(&vk, s, 0x1000, 0x2000, 8418 * 1024), .{.{ vk.add, vp.Add }});
    try expectPacked(vit_hip.rope(&vk, s, 0x1000, 0x2000, 0x3000, 8418), .{.{ vk.rope, vp.Rope }});
    try expectPacked(vit_hip.attention(&vk, s, 0x1000, 0x2000, 8418), .{.{ vk.attention, vp.Attention }});
    try expectPacked(vit_hip.siluMul(&vk, s, 0x1000, 0x2000, 8418), .{.{ vk.silu_mul, vp.SiluMul }});
    try expectPacked(vit_hip.gelu(&vk, s, 0x1000, 968 * 5120), .{.{ vk.gelu, vp.Gelu }});
    try expectPacked(vit_hip.unfold(&vk, s, 0x1000, 0x2000, .{ .best_h = 1078, .best_w = 1918, .n_vit_h = 77, .n_vit_w = 137, .n_llm_h = 26, .n_llm_w = 46 }), .{.{ vk.unfold, vp.Unfold }});
    try expectPacked(vit_hip.span(&vk, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 44, 22), .{.{ vk.span, vp.Span }});
    vkw.quant_rht128_row = fake(&n);
    vkw.quant_rht128_1024 = fake(&n);
    vkw.rms_norm_rht128_q8 = fake(&n);
    vkw.silu_mul_rht128_q8 = fake(&n);
    vkw.linear_w8a8 = fake(&n);
    vkw.linear_add_w8a8 = fake(&n);
    vkw.rope_q8 = fake(&n);
    vkw.attention_i8qk = fake(&n);
    try std.testing.expect(vkw.hasW8a8());
    try expectPacked(vit_hip.quantRht128Row(&vkw, s, 0x1000, 0x2000, 0x3000, 968, 9216), .{.{ vkw.quant_rht128_row.?, vp.QuantRht128Row }});
    try expectPacked(vit_hip.quantRht128_1024(&vkw, s, 0x1000, 0x2000, 0x3000, 8418), .{.{ vkw.quant_rht128_1024.?, vp.QuantRht128_1024 }});
    try expectPacked(vit_hip.rmsNormRht128Q8(&vkw, s, 0x1000, 0x2000, 0x3000, 0x4000, 8418), .{.{ vkw.rms_norm_rht128_q8.?, vp.RmsNormRht128Q8 }});
    try expectPacked(vit_hip.siluMulRht128Q8(&vkw, s, 0x1000, 0x2000, 0x3000, 8418), .{.{ vkw.silu_mul_rht128_q8.?, vp.SiluMulRht128Q8 }});
    try expectPacked(vit_hip.linearW8a8(&vkw, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 8418, 3072, 1024), .{.{ vkw.linear_w8a8.?, vp.LinearW8a8 }});
    try expectPacked(vit_hip.linearAddW8a8(&vkw, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 8418, 1024, 1024), .{.{ vkw.linear_add_w8a8.?, vp.LinearW8a8 }});
    try expectPacked(vit_hip.ropeQ8(&vkw, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8418), .{.{ vkw.rope_q8.?, vp.RopeQ8 }});
    try expectPacked(vit_hip.attentionI8qk(&vkw, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 8418), .{.{ vkw.attention_i8qk.?, vp.AttentionI8qk }});
}
