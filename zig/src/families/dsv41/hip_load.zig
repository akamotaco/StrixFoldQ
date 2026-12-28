//! The family's kernel sets from the AMD kit (HIP builds only: model.zig's HIP branch; a CUDA build never references
//! this file). The helpers are glue.* (glue.hip), aux.* (aux*.hip), dense.* (dense.hip), fp8.* (fp8.hip), and fitq.*
//! (fitq_moe.hip, fitq_linear.hip) in the kit's registry; each is bound with the parameter list its launcher packs, so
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
    pub const HcMean4 = extern struct { h: u64, out: u64, os: i64, rows: i32, d: i32 };
    // w-tri's kernels for Triton launches (tri_aux.zig): one by-value struct each
    pub const AuxAttn = extern struct { a: tri_aux.AttnArgs };
    pub const AuxAttnRot1024 = extern struct { a: tri_aux.AttnRot1024Args };
    pub const AuxIndex = extern struct { a: tri_aux.IndexArgs };
    pub const AuxIndexDec = extern struct { a: tri_aux.IndexDecArgs };
    pub const AuxIndexApprox = extern struct { a: tri_aux.IndexApproxArgs };
    pub const AuxGatherTiles = extern struct { a: tri_aux.GatherTilesArgs };
    pub const AuxTopkPruned = extern struct { a: tri_aux.TopkPrunedArgs };
    pub const AuxHcMix = extern struct { a: tri_aux.HcMixArgs };
    pub const AuxHcMixC = extern struct { a: tri_aux.HcMixCArgs };
    pub const AuxHcFinish = extern struct { a: tri_aux.HcFinishArgs };
    pub const AuxEngramGate = extern struct { a: tri_aux.EngramGateArgs };
    pub const AuxGate = extern struct { a: tri_aux.GateArgs };
    pub const AuxRoute = extern struct { a: tri_aux.RouteArgs };
    pub const AuxRowmmParts = extern struct { a: tri_aux.RowmmPartsArgs };
    pub const AuxRopeHeads = extern struct { a: tri_aux.RopeHeadsArgs };
    pub const AuxKvNormRope = extern struct { a: tri_aux.KvNormRopeArgs };
    pub const AuxRmsnormRopeFp4Store = extern struct { a: tri_aux.RmsnormRopeFp4StoreArgs };
    pub const AuxRopeFp4QdP2 = extern struct { a: tri_aux.RopeFp4QdP2Args };
    pub const AuxMarkovRace = extern struct { a: tri_aux.MarkovRaceArgs };
    pub const AuxMarkovBias = extern struct { a: tri_aux.MarkovBiasArgs };

    // dense.zig (dense.hip / fp8.hip)
    pub const DenseGemv = extern struct { w: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const DenseGemvBf16 = extern struct { w: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64 };
    pub const DenseGemmWmmaF32 = extern struct { w: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const Fp8Gemv = extern struct { w: u64, scales: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const Fp8GemvBf16 = extern struct { w: u64, scales: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64 };
    pub const Fp8Multi = extern struct { a: dense_mod.Fp8MultiArgs };
    pub const Fp8SharedSwiglu = extern struct { w1: u64, s1: u64, w3: u64, s3: u64, x: u64, h: u64, k: i32, n: i32, rows: i32, ldx: i64, ldh: i64, limit: f32 };
    pub const Fp8SharedSwigluPre = extern struct { w1: u64, s1: u64, w3: u64, s3: u64, x: u64, h: u64, m: i32, n: i32, k: i32, ldx: i64, ldh: i64, limit: f32 };
    pub const Fp8GemmWmmaF32 = extern struct { w: u64, scales: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const Fp8GemmWmmaBf16 = extern struct { w: u64, scales: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64 };
    pub const Fp8GemmWmmaAddBf16 = extern struct { w: u64, scales: u64, x: u64, add_src: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64 };
    pub const DenseSwiglu = extern struct { g: u64, u: u64, ld: i64, h: u64, ldh: i64, rows: i32, width: i32, limit: f32 };
    // fitq_experts.zig: every fitq.moe.* kernel takes tf_ds_fitq_moe_args (240 B), fitq2.moe.* takes tf_ds_fitq2_moe_args (240 B)
    pub const FitqMoe = extern struct { a: fitq_experts.Args };
    pub const Fitq2Moe = extern struct { a: fitq_experts.Fq2Args };
    // fitq_linear.zig (fitq_linear.hip): native FITQ t4 attention projections & plain8 head
    pub const FitqRotQ = extern struct { x: u64, sign_in: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, k: i32, ldx: i64 };
    pub const FitqRotQRope = extern struct { x: u64, sign_in: u64, cos_t: u64, sin_t: u64, pos: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, groups: i32, rd: i32, ldx: i64 };
    pub const FitqRmsnormRotQ256 = extern struct { x: u64, w_norm: u64, out_norm: u64, sign_in: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, k: i32, ldx: i64, ldo: i64, eps: f32 };
    pub const FitqAttnRot1024 = extern struct { a: fitq_linear.AttnRot1024Args };
    pub const FitqRotF32 = extern struct { x: u64, sign_in: u64, x_rot: u64, rows: i32, ldx: i64 };
    pub const FitqLinDecT4F32 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n: i32, k: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32, accumulate: i32 };
    pub const FitqLinDecT4Bf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n: i32, k: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinDecT4Bf16Rope = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, cos_t: u64, sin_t: u64, pos: u64, n: i32, k: i32, rows: i32, rd: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqWoaDecT4Bf16 = extern struct { st0: u64, st1: u64, st2: u64, st3: u64, sr0: u64, sr1: u64, sr2: u64, sr3: u64, os0: u64, os1: u64, os2: u64, os3: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n_group: i32, k: i32, groups: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinPreT4F32 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32, accumulate: i32 };
    pub const FitqLinPreT4Bf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinPreAddBf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, add_src: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinPreT4Bf16Rope = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, cos_t: u64, sin_t: u64, pos: u64, m: i32, n: i32, k: i32, rd: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqHeadPlain8 = extern struct { q8: u64, s_row: u64, x_rot: u64, y: u64, k: i32, n: i32, rows: i32, ldy: i64 };
    pub const Fitq2DecSmall2 = extern struct { streams1: u64, s_row1: u64, streams2: u64, s_row2: u64, act_i8: u64, act_scale: u64, act_sum: u64, y1_rot: u64, y2_rot: u64, n1: i32, n2: i32, k: i32, rows: i32, unit1: f32, unit2: f32, c_shift: f32 };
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
    pub const FitqMoeRotDual = extern struct {
        a: fitq_experts.Args,
        sh_sign_in: u64,
        sh_act_i8: u64,
        sh_act_scale: u64,
        sh_act_sum: u64,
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
    sameLayout(tri_aux.IndexArgs, C.tf_ds_aux_index_args);
    sameLayout(tri_aux.IndexDecArgs, C.tf_ds_aux_index_dec_args);
    sameLayout(tri_aux.IndexApproxArgs, C.tf_ds_aux_index_approx_args);
    sameLayout(tri_aux.GatherTilesArgs, C.tf_ds_aux_gather_tiles_args);
    sameLayout(tri_aux.TopkPrunedArgs, C.tf_ds_aux_topk_pruned_args);
    sameLayout(fitq_linear.AttnRot1024Args, C.tf_ds_fitq_attn_rot1024_args);
    sameLayout(tri_aux.HcMixArgs, C.tf_ds_aux_hc_mix_args);
    sameLayout(tri_aux.HcMixCArgs, C.tf_ds_aux_hc_mix_c_args);
    sameLayout(tri_aux.HcFinishArgs, C.tf_ds_aux_hc_finish_args);
    sameLayout(tri_aux.EngramGateArgs, C.tf_ds_aux_engram_gate_args);
    sameLayout(tri_aux.RouteArgs, C.tf_ds_aux_route_args);
    sameLayout(tri_aux.RowmmPartsArgs, C.tf_ds_aux_rowmm_parts_args);
    sameLayout(tri_aux.GateArgs, C.tf_ds_aux_gate_args);
    sameLayout(tri_aux.RopeHeadsArgs, C.tf_ds_aux_rope_heads_args);
    sameLayout(tri_aux.KvNormRopeArgs, C.tf_ds_aux_kv_norm_rope_args);
    sameLayout(tri_aux.RmsnormRopeFp4StoreArgs, C.tf_ds_aux_rmsnorm_rope_fp4_store_args);
    sameLayout(tri_aux.RopeFp4QdP2Args, C.tf_ds_aux_rope_fp4qd_p2_args);
    sameLayout(tri_aux.MarkovKey, C.tf_ds_markov_key);
    sameLayout(tri_aux.MarkovRaceArgs, C.tf_ds_aux_markov_race_args);
    sameLayout(tri_aux.MarkovBiasArgs, C.tf_ds_aux_markov_bias_args);
    sameLayout(fitq_experts.Args, C.tf_ds_fitq_moe_args);
    sameLayout(fitq_experts.ExpertDesc, C.tf_ds_fq2_expert_desc);
    sameLayout(fitq_experts.Fq2Args, C.tf_ds_fitq2_moe_args);
    sameLayout(dense_mod.Fp8MultiArgs, C.tf_ds_fp8_multi_args);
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
        .fp8_gemv_wmma_ks4 = try optional(kit, "fp8.gemv_wmma_ks4", params.Fp8Gemv),
        .fp8_gemv_wmma_ks8 = try optional(kit, "fp8.gemv_wmma_ks8", params.Fp8Gemv),
        .fp8_gemv_bf16_wmma_ks8 = try optional(kit, "fp8.gemv_bf16_wmma_ks8", params.Fp8GemvBf16),
        .fp8_gemv_multi_wmma_ks8 = try optional(kit, "fp8.gemv_multi_wmma_ks8", params.Fp8Multi),
        .fp8_shared_swiglu_wmma_ks8 = try optional(kit, "fp8.shared_swiglu_wmma_ks8", params.Fp8SharedSwiglu),
        .fp8_shared_swiglu_pre_128 = try optional(kit, "fp8.shared_swiglu_pre_128", params.Fp8SharedSwigluPre),
        .fp8_gemm_wmma_128_f32 = try optional(kit, "fp8.gemm_wmma_128_f32", params.Fp8GemmWmmaF32),
        .fp8_gemm_wmma_128_bf16 = try optional(kit, "fp8.gemm_wmma_128_bf16", params.Fp8GemmWmmaBf16),
        .fp8_gemm_wmma_128_add_bf16 = try optional(kit, "fp8.gemm_wmma_128_add_bf16", params.Fp8GemmWmmaAddBf16),
        .fp8_gemm_wmma_64_f32 = try optional(kit, "fp8.gemm_wmma_64_f32", params.Fp8GemmWmmaF32),
        .fp8_gemm_wmma_64_bf16 = try optional(kit, "fp8.gemm_wmma_64_bf16", params.Fp8GemmWmmaBf16),
        .fp8_gemm_wmma_64_add_bf16 = try optional(kit, "fp8.gemm_wmma_64_add_bf16", params.Fp8GemmWmmaAddBf16),
        .fp8_moe_q4_gateup = try optional(kit, "fp8.moe_q4_gateup", params.FitqMoe),
        .fp8_moe_q4_down = try optional(kit, "fp8.moe_q4_down", params.FitqMoe),
    };
}

/// fitq_moe.hip & fitq2_moe.hip kernels (FITQ 1.0 t3 & FITQ 2.0 mixed-code routed experts): null when absent from the kit.
pub fn fitqExperts(kit: *const gpu.Kit) !?fitq_experts.Kernels {
    const p = params.FitqMoe;
    const p2 = params.Fitq2Moe;
    const rot_in = try optional(kit, "fitq.moe.rot_in", p) orelse return null;
    return .{
        .rot_quant_in = rot_in,
        .rot_quant_in_dual = try optional(kit, "fitq.moe.rot_in_dual", params.FitqMoeRotDual),
        .rot_quant_in_dual_row = try optional(kit, "fitq.moe.rot_in_dual_row", params.FitqMoeRotDual),
        .rot_quant_in_route = try optional(kit, "fitq.moe.rot_in_route", p),
        .rot_quant_in_route_dual = try optional(kit, "fitq.moe.rot_in_route_dual", params.FitqMoeRotDual),
        .rot_quant_mid = try bind(kit, "fitq.moe.rot_mid", p),
        .decode_route = try bind(kit, "fitq.moe.dec_route", p),
        .prefill_route = try bind(kit, "fitq.moe.pre_route", p),
        .gateup_dec_ks4 = try bind(kit, "fitq.moe.gateup_dec_ks4", p),
        .down_dec = try bind(kit, "fitq.moe.down_dec", p),
        .gateup_pre = try bind(kit, "fitq.moe.gateup_pre", p),
        .gateup_pre128 = try optional(kit, "fitq.moe.gateup_pre128", p),
        .down_pre = try bind(kit, "fitq.moe.down_pre", p),
        .down_pre_bf16 = try optional(kit, "fitq.moe.down_pre_bf16", p),
        .down_pre128_bf16 = try optional(kit, "fitq.moe.down_pre128_bf16", p),
        .combine = try bind(kit, "fitq.moe.combine", p),
        .combine_add = try optional(kit, "fitq.moe.combine_add", p),
        .combine_bf16 = try optional(kit, "fitq.moe.combine_bf16", p),
        .fq2_rot_in = try optional(kit, "fitq2.moe.rot_in", p2),
        .fq2_rot_in_route = try optional(kit, "fitq2.moe.rot_in_route", p2),
        .fq2_rot_mid = try optional(kit, "fitq2.moe.rot_mid", p2),
        .fq2_dec_route = try optional(kit, "fitq2.moe.dec_route", p2),
        .fq2_pre_route = try optional(kit, "fitq2.moe.pre_route", p2),
        .fq2_gateup_dec = try optional(kit, "fitq2.moe.gateup_dec", p2),
        .fq2_down_dec = try optional(kit, "fitq2.moe.down_dec", p2),
        .fq2_gateup_pre = try optional(kit, "fitq2.moe.gateup_pre", p2),
        .fq2_down_pre = try optional(kit, "fitq2.moe.down_pre", p2),
        .fq2_down_pre_bf16 = try optional(kit, "fitq2.moe.down_pre_bf16", p2),
        .fq2_combine = try optional(kit, "fitq2.moe.combine", p2),
        .fq2_combine_add = try optional(kit, "fitq2.moe.combine_add", p2),
        .fq2_combine_bf16 = try optional(kit, "fitq2.moe.combine_bf16", p2),
    };
}

/// fitq_linear.hip's kernels (native FITQ t4 linears & plain8 head): null when absent from the kit.
pub fn fitqLinear(kit: *const gpu.Kit) !?fitq_linear.Kernels {
    const p = params;
    const rot128 = try optional(kit, "fitq.lin.rot_q_128", p.FitqRotQ) orelse return null;
    return .{
        .rot_q_128 = rot128,
        .rot_q_256 = try bind(kit, "fitq.lin.rot_q_256", p.FitqRotQ),
        .rmsnorm_rot_q_256 = try optional(kit, "fitq.lin.rmsnorm_rot_q_256", p.FitqRmsnormRotQ256),
        .rot_q_1024 = try bind(kit, "fitq.lin.rot_q_1024", p.FitqRotQ),
        .rot_q_1024_rope = try optional(kit, "fitq.lin.rot_q_1024_rope", p.FitqRotQRope),
        .attn_merge_rope_rot1024 = try optional(kit, "fitq.lin.attn_merge_rope_rot1024", p.FitqAttnRot1024),
        .rot_f32_1024 = try bind(kit, "fitq.lin.rot_f32_1024", p.FitqRotF32),
        .dec_t4_f32 = try bind(kit, "fitq.lin.dec_t4_f32", p.FitqLinDecT4F32),
        .dec_t4_bf16 = try bind(kit, "fitq.lin.dec_t4_bf16", p.FitqLinDecT4Bf16),
        .dec_t4_bf16_rope = try optional(kit, "fitq.lin.dec_t4_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .woa_dec_t4_bf16 = try bind(kit, "fitq.lin.woa_dec_t4_bf16", p.FitqWoaDecT4Bf16),
        .woa_dec_t4_rot_q_b128 = try optional(kit, "fitq.lin.woa_dec_t4_rot_q_b128", p.Fitq2WoaRotQ),
        .pre_t4_f32 = try bind(kit, "fitq.lin.pre_t4_f32", p.FitqLinPreT4F32),
        .pre_t4_bf16 = try bind(kit, "fitq.lin.pre_t4_bf16", p.FitqLinPreT4Bf16),
        .pre_t4_bf16_rope = try optional(kit, "fitq.lin.pre_t4_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .woa_pre_t4_bf16 = try bind(kit, "fitq.lin.woa_pre_t4_bf16", p.FitqWoaDecT4Bf16),
        .pre_t4_128_f32 = try optional(kit, "fitq.lin.pre_t4_128_f32", p.FitqLinPreT4F32),
        .pre_t4_128_bf16 = try optional(kit, "fitq.lin.pre_t4_128_bf16", p.FitqLinPreT4Bf16),
        .pre_t4_128_bf16_rope = try optional(kit, "fitq.lin.pre_t4_128_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .woa_pre_t4_128_bf16 = try optional(kit, "fitq.lin.woa_pre_t4_128_bf16", p.FitqWoaDecT4Bf16),
        .pre_t4_256_f32 = try optional(kit, "fitq.lin.pre_t4_256_f32", p.FitqLinPreT4F32),
        .pre_t4_256_bf16 = try optional(kit, "fitq.lin.pre_t4_256_bf16", p.FitqLinPreT4Bf16),
        .pre_t4_256_bf16_rope = try optional(kit, "fitq.lin.pre_t4_256_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .woa_pre_t4_256_bf16 = try optional(kit, "fitq.lin.woa_pre_t4_256_bf16", p.FitqWoaDecT4Bf16),
        .woa_pre_t4_128_rot_q_b128 = try optional(kit, "fitq.lin.woa_pre_t4_128_rot_q_b128", p.Fitq2WoaRotQ),
        .woa_pre_t4_256_rot_q_b128 = try optional(kit, "fitq.lin.woa_pre_t4_256_rot_q_b128", p.Fitq2WoaRotQ),
        .head_plain8 = try bind(kit, "fitq.lin.head_plain8", p.FitqHeadPlain8),
        // FITQ 2.0.1 Block-128 kernels (fitq2_linear.hip)
        .fq2_rot_q_b128 = try optional(kit, "fitq2.lin.rot_q_b128", p.FitqRotQ),
        .fq2_rmsnorm_rot_q_b128 = try optional(kit, "fitq2.lin.rmsnorm_rot_q_b128", p.FitqRmsnormRotQ256),
        .fq2_woa_rot_q_b128 = try optional(kit, "fitq2.lin.woa_rot_q_b128", p.FitqRotQ),
        .fq2_woa_rot_q_b128_rope = try optional(kit, "fitq2.lin.woa_rot_q_b128_rope", p.FitqRotQRope),
        .fq2_attn_merge_rope_rot_b128 = try optional(kit, "fitq2.lin.attn_merge_rope_rot_b128", p.FitqAttnRot1024),
        .fq2_dec_fq3p5_f32 = try optional(kit, "fitq2.lin.dec_fq3p5_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq3p5_bf16 = try optional(kit, "fitq2.lin.dec_fq3p5_bf16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq3p5_f32 = try optional(kit, "fitq2.lin.pre_fq3p5_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq3p5_bf16 = try optional(kit, "fitq2.lin.pre_fq3p5_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq4_f32 = try optional(kit, "fitq2.lin.dec_fq4_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq4_bf16 = try optional(kit, "fitq2.lin.dec_fq4_bf16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq4_f32 = try optional(kit, "fitq2.lin.pre_fq4_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq4_bf16 = try optional(kit, "fitq2.lin.pre_fq4_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq5_f32 = try optional(kit, "fitq2.lin.dec_fq5_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq5_bf16 = try optional(kit, "fitq2.lin.dec_fq5_bf16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq5_f32 = try optional(kit, "fitq2.lin.pre_fq5_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq5_bf16 = try optional(kit, "fitq2.lin.pre_fq5_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq5p5_f32 = try optional(kit, "fitq2.lin.dec_fq5p5_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq5p5_bf16 = try optional(kit, "fitq2.lin.dec_fq5p5_bf16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq5p5_f32 = try optional(kit, "fitq2.lin.pre_fq5p5_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq5p5_bf16 = try optional(kit, "fitq2.lin.pre_fq5p5_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq6_f32 = try optional(kit, "fitq2.lin.dec_fq6_f32", p.FitqLinDecT4F32),
        .fq2_dec_fq6_bf16 = try optional(kit, "fitq2.lin.dec_fq6_bf16", p.FitqLinDecT4Bf16),
        .fq2_pre_fq6_f32 = try optional(kit, "fitq2.lin.pre_fq6_f32", p.FitqLinPreT4F32),
        .fq2_pre_fq6_bf16 = try optional(kit, "fitq2.lin.pre_fq6_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_plain8_f32 = try optional(kit, "fitq2.lin.dec_plain8_f32", p.FitqLinDecT4F32),
        .fq2_dec_plain8_bf16 = try optional(kit, "fitq2.lin.dec_plain8_bf16", p.FitqLinDecT4Bf16),
        .fq2_pre_plain8_f32 = try optional(kit, "fitq2.lin.pre_plain8_f32", p.FitqLinPreT4F32),
        .fq2_pre_plain8_bf16 = try optional(kit, "fitq2.lin.pre_plain8_bf16", p.FitqLinPreT4Bf16),
        .fq2_dec_fq3p5_bf16_rope = try optional(kit, "fitq2.lin.dec_fq3p5_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .fq2_pre_fq3p5_bf16_rope = try optional(kit, "fitq2.lin.pre_fq3p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_dec_fq4_bf16_rope = try optional(kit, "fitq2.lin.dec_fq4_bf16_rope", p.FitqLinDecT4Bf16Rope),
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
        .fq2_woa_pre_fq4_bf16 = try optional(kit, "fitq2.lin.woa_pre_fq4_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_dec_plain8_bf16 = try optional(kit, "fitq2.lin.woa_dec_plain8_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_dec_plain8_rot_q_b128 = try optional(kit, "fitq2.lin.woa_dec_plain8_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre_plain8_bf16 = try optional(kit, "fitq2.lin.woa_pre_plain8_bf16", p.FitqWoaDecT4Bf16),
        .fq2_head_fq4_f32 = try optional(kit, "fitq2.lin.head_fq4_f32", p.FitqLinDecT4F32),
        .fq2_head_fq5_f32 = try optional(kit, "fitq2.lin.head_fq5_f32", p.FitqLinDecT4F32),
        .fq2_head_fq6_f32 = try optional(kit, "fitq2.lin.head_fq6_f32", p.FitqLinDecT4F32),
        .fq2_head_plain8_f32 = try optional(kit, "fitq2.lin.head_plain8_f32", p.FitqLinDecT4F32),
        .fq2_dec_small2_fq4 = try optional(kit, "fitq2.lin.dec_small2_fq4", p.Fitq2DecSmall2),
        .fq2_dec_small2_fq5 = try optional(kit, "fitq2.lin.dec_small2_fq5", p.Fitq2DecSmall2),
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
        .fq2_pre128_plain8_add_bf16 = try optional(kit, "fitq2.lin.pre128_plain8_add_bf16", p.FitqLinPreAddBf16),
        .fq2_pre256_fq3p5_f32 = try optional(kit, "fitq2.lin.pre256_fq3p5_f32", p.FitqLinPreT4F32),
        .fq2_pre256_fq3p5_bf16 = try optional(kit, "fitq2.lin.pre256_fq3p5_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre256_fq4_f32 = try optional(kit, "fitq2.lin.pre256_fq4_f32", p.FitqLinPreT4F32),
        .fq2_pre256_fq4_bf16 = try optional(kit, "fitq2.lin.pre256_fq4_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre256_fq5_f32 = try optional(kit, "fitq2.lin.pre256_fq5_f32", p.FitqLinPreT4F32),
        .fq2_pre256_fq5_bf16 = try optional(kit, "fitq2.lin.pre256_fq5_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_fq3p5_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq3p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_fq4_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq4_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_fq5p5_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq5p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_fq6_bf16_rope = try optional(kit, "fitq2.lin.pre128_fq6_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_plain8_bf16_rope = try optional(kit, "fitq2.lin.pre128_plain8_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre256_fq3p5_bf16_rope = try optional(kit, "fitq2.lin.pre256_fq3p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre256_fq4_bf16_rope = try optional(kit, "fitq2.lin.pre256_fq4_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_woa_pre128_fq3p5_bf16 = try optional(kit, "fitq2.lin.woa_pre128_fq3p5_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre256_fq3p5_bf16 = try optional(kit, "fitq2.lin.woa_pre256_fq3p5_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre128_fq4_bf16 = try optional(kit, "fitq2.lin.woa_pre128_fq4_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre256_fq4_bf16 = try optional(kit, "fitq2.lin.woa_pre256_fq4_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre128_plain8_bf16 = try optional(kit, "fitq2.lin.woa_pre128_plain8_bf16", p.FitqWoaDecT4Bf16),
        .fq2_woa_pre128_fq3p5_rot_q_b128 = try optional(kit, "fitq2.lin.woa_pre128_fq3p5_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre128_fq4_rot_q_b128 = try optional(kit, "fitq2.lin.woa_pre128_fq4_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre256_fq4_rot_q_b128 = try optional(kit, "fitq2.lin.woa_pre256_fq4_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_woa_pre128_plain8_rot_q_b128 = try optional(kit, "fitq2.lin.woa_pre128_plain8_rot_q_b128", p.Fitq2WoaRotQ),
        .fq2_shared_swiglu_rot_q_pre128_fq4 = try optional(kit, "fitq2.lin.shared_swiglu_rot_q_pre128_fq4", p.Fitq2SharedSwigluPre128),
        .fq2_rot_q_row = try optional(kit, "fitq2.lin.rot_q_row", p.FitqRotQ),
        .fq2_rmsnorm_rot_q_row = try optional(kit, "fitq2.lin.rmsnorm_rot_q_row", p.FitqRmsnormRotQ256),
        .fq2_pre128_row_fq3p5_f32 = try optional(kit, "fitq2.lin.pre128_row_fq3p5_f32", p.FitqLinPreT4F32),
        .fq2_pre256_row_fq3p5_f32 = try optional(kit, "fitq2.lin.pre256_row_fq3p5_f32", p.FitqLinPreT4F32),
        .fq2_pre128_row_fq4_f32 = try optional(kit, "fitq2.lin.pre128_row_fq4_f32", p.FitqLinPreT4F32),
        .fq2_pre256_row_fq4_f32 = try optional(kit, "fitq2.lin.pre256_row_fq4_f32", p.FitqLinPreT4F32),
        .fq2_pre128_row_fq4_bf16 = try optional(kit, "fitq2.lin.pre128_row_fq4_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre256_row_fq4_bf16 = try optional(kit, "fitq2.lin.pre256_row_fq4_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_row_fq4_bf16_rope = try optional(kit, "fitq2.lin.pre128_row_fq4_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre256_row_fq4_bf16_rope = try optional(kit, "fitq2.lin.pre256_row_fq4_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_row_fq5_f32 = try optional(kit, "fitq2.lin.pre128_row_fq5_f32", p.FitqLinPreT4F32),
        .fq2_pre256_row_fq5_f32 = try optional(kit, "fitq2.lin.pre256_row_fq5_f32", p.FitqLinPreT4F32),
        .fq2_pre128_row_fq5p5_bf16_rope = try optional(kit, "fitq2.lin.pre128_row_fq5p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre256_row_fq5p5_bf16_rope = try optional(kit, "fitq2.lin.pre256_row_fq5p5_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_row_fq6_f32 = try optional(kit, "fitq2.lin.pre128_row_fq6_f32", p.FitqLinPreT4F32),
        .fq2_pre256_row_fq6_f32 = try optional(kit, "fitq2.lin.pre256_row_fq6_f32", p.FitqLinPreT4F32),
        .fq2_pre128_row_fq6_bf16_rope = try optional(kit, "fitq2.lin.pre128_row_fq6_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre256_row_fq6_bf16_rope = try optional(kit, "fitq2.lin.pre256_row_fq6_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre128_row_plain8_f32 = try optional(kit, "fitq2.lin.pre128_row_plain8_f32", p.FitqLinPreT4F32),
        .fq2_pre256_row_plain8_f32 = try optional(kit, "fitq2.lin.pre256_row_plain8_f32", p.FitqLinPreT4F32),
        .fq2_pre128_row_plain8_bf16 = try optional(kit, "fitq2.lin.pre128_row_plain8_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre256_row_plain8_bf16 = try optional(kit, "fitq2.lin.pre256_row_plain8_bf16", p.FitqLinPreT4Bf16),
        .fq2_pre128_row_plain8_bf16_rope = try optional(kit, "fitq2.lin.pre128_row_plain8_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_pre256_row_plain8_bf16_rope = try optional(kit, "fitq2.lin.pre256_row_plain8_bf16_rope", p.FitqLinPreT4Bf16Rope),
        .fq2_shared_swiglu_rot_q_pre128_row_fq4 = try optional(kit, "fitq2.lin.shared_swiglu_rot_q_pre128_row_fq4", p.Fitq2SharedSwigluPre128),
        .fq2_shared_swiglu_bf16_pre128_row_fq4 = try optional(kit, "fitq2.lin.shared_swiglu_bf16_pre128_row_fq4", p.Fitq2SharedSwigluPre128),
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
        .pointwise = undefined,
        .movement = undefined,
        .family = undefined,
        .kit_owned = true,
        .to_f32 = try bind(kit, "glue.bf16_to_f32", p.Convert),
        .f16_to_f32 = try bind(kit, "glue.f16_to_f32", p.Convert),
        .add2_bf16 = try bind(kit, "glue.add2_bf16", p.Add2Bf16),
        .topk_i64 = try bind(kit, "aux.topk_i64", p.TopkI64),
        .topk_indices = try bind(kit, "aux.topk_indices", p.TopkIndices),
        .scatter = try bind(kit, "glue.scatter_rows", p.ScatterRows),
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
        .dspark_conf = try optional(kit, "glue.dspark_conf", p.DsparkConf),
        .embed_init_int8row = try optional(kit, "glue.embed_init_int8row", p.EmbedInitInt8Row),
        .gpu_clock = try optional(kit, "glue.clock", p.Clock), // profiles only
        .clock_ns_q32 = nsPerTickQ32(wall_clock_hz),
    };
}

pub fn exact(kit: *const gpu.Kit) !exact_mod.Exact {
    const p = params;
    return .{
        .module = undefined,
        .kit_owned = true,
        .k_rms_norm = try bind(kit, "aux.rms_norm", p.RmsNorm),
        .k_compress2 = try bind(kit, "aux.compress2", p.Compress2),
        .k_rope = try bind(kit, "aux.rope", p.Rope),
        .k_bf16_scale = try bind(kit, "aux.bf16_scale", p.Bf16Scale),
        .k_hc_mean4 = try bind(kit, "aux.hc_mean4", p.HcMean4),
    };
}

/// w-tri's kernels for the launches `which` names (TF_DS_AUX); the others stay null (Triton, or hipBLAS for the gates).
/// Each is the kit entry of its compiled shape (registry.json's spec: tri_aux.zig's constants).
pub fn aux(kit: *const gpu.Kit, which: tri_aux.Which) !tri_aux.Aux {
    const p = params;
    return .{
        .attn = if (which.attn) (try gpu.Kernel("aux.sparse_attn", p.AuxAttn).bind(kit, &aux_specs.attn)).f else null,
        .attn_rot1024 = if (which.attn) try optionalSpec(kit, "aux.sparse_attn_rot1024", p.AuxAttnRot1024, &aux_specs.attn) else null,
        .attn_rot_b128 = if (which.attn) try optionalSpec(kit, "aux.sparse_attn_rot_b128", p.AuxAttnRot1024, &aux_specs.attn) else null,
        .index = if (which.index) (try gpu.Kernel("aux.index_rows", p.AuxIndex).bind(kit, &aux_specs.index)).f else null,
        .index_kt = if (which.index) try optionalSpec(kit, "aux.index_rows_kt", p.AuxIndex, &aux_specs.index) else null,
        .index_st = if (which.index) try optionalSpec(kit, "aux.index_rows_st", p.AuxIndex, &aux_specs.index) else null,
        .index_pooled = if (which.index) try optionalSpec(kit, "aux.index_rows_pooled", p.AuxIndex, &aux_specs.index) else null,
        .index_dec = if (which.index) try optionalSpec(kit, "aux.index_dec", p.AuxIndexDec, &aux_specs.index) else null,
        .index_pack_k_i4 = if (which.index) try optionalSpec(kit, "aux.index_pack_k_i4", p.AuxIndexApprox, &aux_specs.index) else null,
        .index_pack_q_i4 = if (which.index) try optionalSpec(kit, "aux.index_pack_q_i4", p.AuxIndexApprox, &aux_specs.index) else null,
        .index_s1_iu4 = if (which.index) try optionalSpec(kit, "aux.index_s1_iu4", p.AuxIndexApprox, &aux_specs.index) else null,
        .index_s2_finish = if (which.index) try optionalSpec(kit, "aux.index_s2_finish", p.AuxIndexApprox, &aux_specs.gather_tiles) else null,
        .gather_tiles = if (which.index) try optionalSpec(kit, "aux.gather_tiles", p.AuxGatherTiles, &aux_specs.gather_tiles) else null,
        .topk_pruned = if (which.index) try optionalSpec(kit, "aux.topk_pruned", p.AuxTopkPruned, &aux_specs.gather_tiles) else null,
        .topk_pruned_f32 = if (which.index) try optionalSpec(kit, "aux.topk_pruned_f32", p.AuxTopkPruned, &aux_specs.gather_tiles) else null,
        .hc_mix = if (which.hc) (try gpu.Kernel("aux.hc_mix_pf", p.AuxHcMix).bind(kit, &aux_specs.hc)).f else null,
        .hc_mix_c = if (which.hc) try optionalSpec(kit, "aux.hc_mix_pf_c", p.AuxHcMixC, &aux_specs.hc) else null,
        .hc_mix_dec = if (which.hc) try optionalSpec(kit, "aux.hc_mix_dec", p.AuxHcMix, &aux_specs.hc) else null,
        .hc_finish = if (which.hc) try optionalSpec(kit, "aux.hc_finish", p.AuxHcFinish, &aux_specs.hc) else null,
        .hc_finish_c = if (which.hc) try optionalSpec(kit, "aux.hc_finish_c", p.AuxHcFinish, &aux_specs.hc) else null,
        .engram_gate = if (which.hc) try optionalSpec(kit, "aux.engram_gate", p.AuxEngramGate, &aux_specs.engram_gate) else null,
        .gate = if (which.gate) (try gpu.Kernel("aux.gate_logits", p.AuxGate).bind(kit, &aux_specs.gate)).f else null,
        .gate32 = if (which.idxw) (try gpu.Kernel("aux.gate_logits", p.AuxGate).bind(kit, &aux_specs.gate32)).f else null,
        .route = if (which.gate) try optional(kit, "aux.route", p.AuxRoute) else null,
        .rowmm_parts = if (which.gate) try optionalSpec(kit, "aux.rowmm_parts", p.AuxRowmmParts, &aux_specs.rowmm_w2) else null,
        .rowmm_parts_small = if (which.gate) try optionalSpec(kit, "aux.rowmm_parts", p.AuxRowmmParts, &aux_specs.rowmm_w4) else null,
        .rope = if (which.rope) (try gpu.Kernel("aux.rope_heads", p.AuxRopeHeads).bind(kit, &aux_specs.rope)).f else null,
        .kv_norm_rope = if (which.rope) try optional(kit, "aux.kv_norm_rope", p.AuxKvNormRope) else null,
        .rmsnorm_rope_fp4_store = if (which.rope) try optional(kit, "aux.rmsnorm_rope_fp4_store", p.AuxRmsnormRopeFp4Store) else null,
        .rope_fp4qd_p2 = if (which.rope) try optional(kit, "aux.rope_fp4qd_p2", p.AuxRopeFp4QdP2) else null,
        // a kit without it (an older one) drafts every stream greedily
        .markov_race = try optional(kit, "aux.markov_race", p.AuxMarkovRace),
        .markov_bias = if (which.gate) try optional(kit, "aux.markov_bias", p.AuxMarkovBias) else null,
    };
}

/// The aux kernels' registry specs.
const aux_specs = struct {
    const attn = [_]gpu.kit.SpecItem{ .{ .key = "heads", .value = tri_aux.attn_heads }, .{ .key = "hd", .value = tri_aux.attn_hd } };
    const index = [_]gpu.kit.SpecItem{ .{ .key = "heads", .value = tri_aux.index_heads }, .{ .key = "dim", .value = tri_aux.index_dim } };
    const gather_tiles = [_]gpu.kit.SpecItem{.{ .key = "bn", .value = tri_aux.gather_tiles_bn }};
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
        .{ "aux.sparse_attn", &aux_specs.attn, 256 }, .{ "aux.sparse_attn_rot1024", &aux_specs.attn, 256 }, .{ "aux.sparse_attn_rot_b128", &aux_specs.attn, 256 }, .{ "aux.index_rows", &aux_specs.index, 256 },
        .{ "aux.index_rows_kt", &aux_specs.index, 256 }, .{ "aux.index_rows_st", &aux_specs.index, 256 }, .{ "aux.index_rows_pooled", &aux_specs.index, 256 }, .{ "aux.index_dec", &aux_specs.index, 256 },
        .{ "aux.index_pack_k_i4", &aux_specs.index, 256 }, .{ "aux.index_pack_q_i4", &aux_specs.index, 256 }, .{ "aux.index_s1_iu4", &aux_specs.index, 512 }, .{ "aux.index_s2_finish", &aux_specs.gather_tiles, 512 },
        .{ "aux.gather_tiles", &aux_specs.gather_tiles, tri_aux.gather_tiles_block },
        .{ "aux.topk_pruned", &aux_specs.gather_tiles, tri_aux.topk_pruned_block },
        .{ "aux.topk_pruned_f32", &aux_specs.gather_tiles, tri_aux.topk_pruned_block },
        .{ "aux.hc_mix_pf", &aux_specs.hc, 256 }, .{ "aux.hc_mix_pf_c", &aux_specs.hc, 256 },
        .{ "aux.hc_mix_dec", &aux_specs.hc, tri_aux.hc_dec_block }, .{ "aux.hc_finish", &aux_specs.hc, tri_aux.hc_finish_block }, .{ "aux.hc_finish_c", &aux_specs.hc, tri_aux.hc_finish_block },
        .{ "aux.engram_gate", &aux_specs.engram_gate, tri_aux.engram_gate_block },
        .{ "aux.gate_logits", &aux_specs.gate, 256 }, .{ "aux.gate_logits", &aux_specs.gate32, tri_aux.gate32_block },
        .{ "aux.route", &aux_specs.rope, tri_aux.route_block },
        .{ "aux.rowmm_parts", &aux_specs.rowmm_w2, tri_aux.rowmm_block_w2 },
        .{ "aux.rowmm_parts", &aux_specs.rowmm_w4, tri_aux.rowmm_block_w4 },
        .{ "aux.rope_heads", &aux_specs.rope, 256 },
        .{ "aux.kv_norm_rope", &aux_specs.rope, tri_aux.kv_norm_rope_block },
        .{ "aux.rmsnorm_rope_fp4_store", &aux_specs.rope, 256 },
        .{ "aux.rope_fp4qd_p2", &aux_specs.rope, 256 },
        .{ "aux.markov_race", &aux_specs.rope, tri_aux.markov_race_block },
        .{ "aux.markov_bias", &aux_specs.rope, tri_aux.markov_bias_block },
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
        .pointwise = undefined, .movement = undefined, .family = undefined, .kit_owned = true,
        .to_f32 = fake(&n), .f16_to_f32 = fake(&n), .add2_bf16 = fake(&n), .topk_i64 = fake(&n), .topk_indices = fake(&n),
        .scatter = fake(&n), .cand_fast = fake(&n), .iota_vis = fake(&n), .l2_prefetch = fake(&n), .block_max = fake(&n),
        .pool_pick = fake(&n), .apply_pool = fake(&n), .strided = fake(&n), .gather = fake(&n),
        .copy16 = fake(&n), .argmax_rows = fake(&n), .head_argmax_local = fake(&n), .head_topk64_local = fake(&n), .dspark_conf = fake(&n), .embed_init_int8row = fake(&n), .gpu_clock = fake(&n), .clock_ns_q32 = 1,
    };
    const x: exact_mod.Exact = .{
        .module = undefined, .kit_owned = true, .k_rms_norm = fake(&n), .k_compress2 = fake(&n), .k_rope = fake(&n),
        .k_bf16_scale = fake(&n), .k_hc_mean4 = fake(&n),
    };
    const s: gpu.Stream = .{ .d = &fake_driver, .handle = @ptrFromInt(0x20) };
    const p = params;
    try expectPacked(o.toF32(s, 16, 32, 100), .{.{ o.to_f32, p.Convert }});
    try expectPacked(o.f16ToF32(s, 16, 32, 100), .{.{ o.f16_to_f32, p.Convert }});
    try expectPacked(o.add2Bf16(s, 16, 32, 48, 100), .{.{ o.add2_bf16, p.Add2Bf16 }});
    try expectPacked(o.topkI64(s, 16, 4096, 2, 4096, 512, 32), .{.{ o.topk_i64, p.TopkI64 }});
    try expectPacked(o.topkIndices(s, 16, 4096, 2, 4096, 2048, 32, 48), .{.{ o.topk_indices, p.TopkIndices }});
    try expectPacked(o.scatterRows(s, 16, 1024, 32, 48, 1024, 1024, 4), .{.{ o.scatter, p.ScatterRows }});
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
    try expectPacked(x.hcMean4(s, 16, 32, 5120, 4, 5120), .{.{ x.k_hc_mean4, p.HcMean4 }});

    // w-tri's kernels for Triton launches, through the Triton wrappers that hand them over (prompt-chunk shapes)
    const ax: tri_aux.Aux = .{ .attn = fake(&n), .index = fake(&n), .index_kt = fake(&n), .index_pooled = fake(&n), .index_dec = fake(&n), .gather_tiles = fake(&n), .topk_pruned = fake(&n), .hc_mix = fake(&n), .hc_mix_dec = fake(&n), .hc_finish = fake(&n), .engram_gate = fake(&n), .gate = fake(&n), .gate32 = fake(&n), .route = fake(&n), .rowmm_parts = fake(&n), .rowmm_parts_small = fake(&n), .rope = fake(&n), .kv_norm_rope = fake(&n), .rmsnorm_rope_fp4_store = fake(&n), .rope_fp4qd_p2 = fake(&n), .markov_race = fake(&n), .markov_bias = fake(&n) };
    const t: @import("tri.zig").Tri = .{ .stream = s, .aux = &ax };
    const attn = @import("tri_attn.zig");
    try expectPacked(attn.sparseAttn(t, .{ .q = 16, .out = 32, .rows = 2048, .h = 32, .hd = 512, .sink = 48, .wsrc = 64, .wsrc_rows = 2048, .wlo = 80, .ring = false, .comp = .{ .fp4 = .{ .codes = 96, .scales = 112 } }, .idx = 128, .n_idx = 512, .pos = 144, .scale = 0.044194173, .window = 128 }), .{.{ ax.attn.?, p.AuxAttn }});
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, null, true, 112, false, 2048, 32, 128), .{.{ ax.index_kt.?, p.AuxIndex }});
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, null, false, null, false, 2048, 32, 128), .{.{ ax.index.?, p.AuxIndex }});
    try expectPacked(dropValue(@import("tri_index.zig").indexScorePooled(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 32768, 96, 112, 4096, 8, 256, 32, 128)), .{.{ ax.index_pooled.?, p.AuxIndex }});
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, 128, false, null, false, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(@import("tri_index.zig").indexKeys(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 128, .{ .mask = 144, .stride = 64 }, 128, 112, 512, 96, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(@import("tri_index.zig").indexKeysCand(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 65536, 144, 64, 64, 128, 128, 96, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(dropValue(@import("tri_hc.zig").hcMixPf(t, 16, 32, 48, .{ .gathered = 64, .world = 2, .h_out = 80 }, 96, 112, 2048, 5120)), .{.{ ax.hc_mix.?, p.AuxHcMix }});
    try expectPacked(dropValue(@import("tri_hc.zig").hcPrePf(t, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, .{ .gathered = 192, .world = 2, .h_out = 208 }, 1024, 5120)), .{ .{ ax.hc_mix.?, p.AuxHcMix }, .{ ax.hc_finish.?, p.AuxHcFinish } });
    try expectPacked(@import("tri_basic.zig").hcPre(t, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, 1024, 5120), .{ .{ ax.hc_mix.?, p.AuxHcMix }, .{ ax.hc_finish.?, p.AuxHcFinish } });
    // Pack D1 & D2 fused launchers: sparse_attn_rot1024, hc_mix_pf_c + hc_finish_c
    var ax_d = ax;
    ax_d.attn_rot1024 = fake(&n);
    ax_d.attn_rot_b128 = fake(&n);
    ax_d.hc_mix_c = fake(&n);
    ax_d.hc_finish_c = fake(&n);
    const t_d: @import("tri.zig").Tri = .{ .stream = s, .aux = &ax_d };
    try expectPacked(attn.sparseAttn(t_d, .{ .q = 16, .out = 32, .rows = 2048, .h = 32, .hd = 512, .sink = 48, .wsrc = 64, .wsrc_rows = 2048, .wlo = 80, .ring = false, .comp = .{ .fp4 = .{ .codes = 96, .scales = 112 } }, .idx = 128, .n_idx = 512, .pos = 144, .scale = 0.044194173, .window = 128, .rot1024 = .{ .cos_t = 160, .sin_t = 176, .sign_in = 192, .act_i8 = 208, .act_scale = 224, .act_sum = 240, .rd = 64 } }), .{.{ ax_d.attn_rot1024.?, p.AuxAttnRot1024 }});
    try expectPacked(attn.sparseAttn(t_d, .{ .q = 16, .out = 32, .rows = 2048, .h = 32, .hd = 512, .sink = 48, .wsrc = 64, .wsrc_rows = 2048, .wlo = 80, .ring = false, .comp = .{ .fp4 = .{ .codes = 96, .scales = 112 } }, .idx = 128, .n_idx = 512, .pos = 144, .scale = 0.044194173, .window = 128, .rot1024 = .{ .cos_t = 160, .sin_t = 176, .sign_in = 192, .act_i8 = 208, .act_scale = 224, .act_sum = 240, .rd = 64, .b128 = true } }), .{.{ ax_d.attn_rot_b128.?, p.AuxAttnRot1024 }});
    try expectPacked(dropValue(@import("tri_hc.zig").hcPrePf(t_d, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, .{ .gathered = 192, .world = 2, .h_out = 208 }, 1024, 5120)), .{ .{ ax_d.hc_mix_c.?, p.AuxHcMixC }, .{ ax_d.hc_finish_c.?, p.AuxHcFinish } });
    try expectPacked(@import("tri_basic.zig").hcPre(t_d, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, 1024, 5120), .{ .{ ax_d.hc_mix_c.?, p.AuxHcMixC }, .{ ax_d.hc_finish_c.?, p.AuxHcFinish } });
    try expectPacked(@import("tri_basic.zig").engramGate(t, 16, 32, 48, 64, 1e-6, 1024, 5120), .{.{ ax.engram_gate.?, p.AuxEngramGate }});
    const norm = @import("tri_norm.zig");
    try expectPacked(dropValue(norm.gateLogits(t, 16, 32, 48, 2048, 5120, 384)), .{ .{ ax.gate.?, p.AuxGate }, .{ ax.gate.?, p.AuxGate } });
    try expectPacked(dropValue(norm.gateLogits(t, 16, 32, 48, 2048, 5120, 32)), .{.{ ax.gate32.?, p.AuxGate }});
    try expectPacked(norm.route(t, 16, 20, 32, 6, 1.5, 384, 48, 64, 6, 384, 7), .{.{ ax.route.?, p.AuxRoute }});
    try expectPacked(dropValue(norm.rowmmGate(t, 16, 5120, 32, 48, 6, 5120, 384)), .{.{ ax.rowmm_parts.?, p.AuxRowmmParts }});
    try expectPacked(dropValue(norm.rowmmGate(t, 16, 5120, 32, 48, 5, 5120, 128)), .{.{ ax.rowmm_parts_small.?, p.AuxRowmmParts }});
    try expectPacked(@import("tri_index.zig").gatherTiles(t, 16, 65536, 32, 48, 64, 65536, 512), .{.{ ax.gather_tiles.?, p.AuxGatherTiles }});
    const no_top: @import("tri_index.zig").TopK = .{ .top = 128, .run = struct {
        fn run(_: ?*anyopaque, _: @import("tri.zig").Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}
    }.run };
    try expectPacked(@import("tri_index.zig").topkSelectPruned(t, 16, 65536, 32, 512, 48, 64, .{ .tpos = 80, .cand = 96, .every = 112 }, no_top, 64, 65536), .{.{ ax.topk_pruned.?, p.AuxTopkPruned }});
    try expectPacked(norm.ropeHeads(t, 16, 32, 48, 64, 64, false, 2048, 32, 512), .{.{ ax.rope.?, p.AuxRopeHeads }});
    try expectPacked(norm.kvNormRope(t, 16, 32, 48, 64, 80, 96, 144, 112, 1e-6, true, 64, 128, 4, 512), .{.{ ax.kv_norm_rope.?, p.AuxKvNormRope }});
    try expectPacked(dropValue(attn.tryRmsnormRopeFp4Store(t, 16, 128, 32, 48, 64, 80, 96, 112, 128, 1e-6, 4, 128, 64, 32, false, false)), .{.{ ax.rmsnorm_rope_fp4_store.?, p.AuxRmsnormRopeFp4Store }});
    try expectPacked(dropValue(attn.tryRopeFp4QdP2(t, 16, 32, 48, 64, 80, 4, 32, 128, 64)), .{.{ ax.rope_fp4qd_p2.?, p.AuxRopeFp4QdP2 }});
    const mk = @import("tri_markov.zig");
    try expectPacked(mk.race(t, ax.markov_race.?, .{ .lg = 16, .tok = 32, .slot = 48, .cache = 64, .stage = 80, .keys = 96, .send = 112, .l_row = 5 * 64640, .t_stride = 6, .c_row = 64640, .s_row = 64640, .n_rows = 4, .n_cols = 64640, .id0 = 64640, .step = 2 }), .{.{ ax.markov_race.?, p.AuxMarkovRace }});
    const mk_m: mk.Markov = .{ .head = 0x1000, .emb = 0x2000, .none = 0x3000, .slot = 0x3000, .world = 2, .rank_dim = 256, .split = true, .n_cols = 64640, .segs = 1, .seg0 = 0, .cols = 64640, .b_tiles = 253, .s_tiles = 64, .n_part = 64, .bp = 64 };
    try expectPacked(mk_m.bias(t, 16, 6, 48, 80, 64640, 4), .{.{ ax.markov_bias.?, p.AuxMarkovBias }});

    // dense.hip, on dense/FP8 shapes
    const dk: dense_mod.Kernels = .{
        .gemv = fake(&n), .swiglu = fake(&n), .gemv_bf16 = fake(&n),
        .gemm_wmma_128_f32 = fake(&n), .gemm_wmma_64_f32 = fake(&n),
        .fp8_gemv_wmma_ks4 = fake(&n), .fp8_gemv_wmma_ks8 = fake(&n),
        .fp8_gemv_bf16_wmma_ks8 = fake(&n), .fp8_gemv_multi_wmma_ks8 = fake(&n),
        .fp8_shared_swiglu_wmma_ks8 = fake(&n),
        .fp8_shared_swiglu_pre_128 = fake(&n),
        .fp8_gemm_wmma_128_f32 = fake(&n), .fp8_gemm_wmma_128_bf16 = fake(&n), .fp8_gemm_wmma_128_add_bf16 = fake(&n),
        .fp8_gemm_wmma_64_f32 = fake(&n), .fp8_gemm_wmma_64_bf16 = fake(&n), .fp8_gemm_wmma_64_add_bf16 = fake(&n),
        .fp8_moe_q4_gateup = fake(&n), .fp8_moe_q4_down = fake(&n),
    };
    const dl: @import("weights.zig").Linear = .{ .k = 4096, .n = 5120, .dense = 0x10000 };
    const dl_sh: @import("weights.zig").Linear = .{ .k = 5120, .n = 1152, .dense = 0x30000 };
    try expectPacked(dense_mod.gemv(&dk, s, dl, 0x1000, 4096, 0x2000, 5120, 6, true), .{.{ dk.gemv, p.DenseGemv }});
    try expectPacked(dense_mod.gemvBf16(&dk, s, dl, 0x1000, 4096, 0x2000, 5120, 6), .{.{ dk.gemv_bf16.?, p.DenseGemvBf16 }});
    const fake_blas: @import("blas.zig").Blas = undefined;
    try expectPacked(dense_mod.gemm(&dk, s, &fake_blas, dl, 0x1000, 4096, 0x2000, 5120, 256, false), .{.{ dk.gemm_wmma_128_f32.?, p.DenseGemmWmmaF32 }});
    try expectPacked(dense_mod.gemm(&dk, s, &fake_blas, dl_sh, 0x1000, 5120, 0x2000, 1152, 256, true), .{.{ dk.gemm_wmma_64_f32.?, p.DenseGemmWmmaF32 }});
    // fp8.hip native FP8 E4M3fn + UE8M0 WMMA decode & prefill dispatch through dense.zig
    const fp8_lg: @import("weights.zig").Linear = .{ .k = 3072, .n = 12800, .dense = 0x80000, .fp8_scales = 0x88000 };
    const fp8_sh: @import("weights.zig").Linear = .{ .k = 5120, .n = 1152, .dense = 0x90000, .fp8_scales = 0x98000 };
    const fp8_w2: @import("weights.zig").Linear = .{ .k = 1152, .n = 5120, .dense = 0xa0000, .fp8_scales = 0xa8000 };
    try expectPacked(dense_mod.gemv(&dk, s, fp8_lg, 0x1000, 3072, 0x2000, 12800, 1, true), .{.{ dk.fp8_gemv_wmma_ks8.?, p.Fp8Gemv }});
    try expectPacked(dense_mod.gemv(&dk, s, fp8_w2, 0x1000, 1152, 0x2000, 5120, 4, true), .{.{ dk.fp8_gemv_wmma_ks4.?, p.Fp8Gemv }});
    try expectPacked(dense_mod.gemvBf16(&dk, s, fp8_sh, 0x1000, 5120, 0x2000, 1152, 1), .{.{ dk.fp8_gemv_bf16_wmma_ks8.?, p.Fp8GemvBf16 }});
    try expectPacked(dense_mod.gemvMulti(&dk, s, &.{ fp8_sh, fp8_sh }, &.{ 0x1000, 0x1000 }, &.{ 5120, 5120 }, &.{ 0x2000, 0x3000 }, &.{ 1152, 1152 }, &.{ true, false }, 4), .{.{ dk.fp8_gemv_multi_wmma_ks8.?, p.Fp8Multi }});
    try expectPacked(dense_mod.sharedSwiglu(&dk, s, fp8_sh, fp8_sh, 0x1000, 5120, 0x2000, 1152, 1, 10.0), .{.{ dk.fp8_shared_swiglu_wmma_ks8.?, p.Fp8SharedSwiglu }});
    try expectPacked(dense_mod.sharedSwigluPre(&dk, s, fp8_sh, fp8_sh, 0x1000, 5120, 0x2000, 1152, 512, 10.0), .{.{ dk.fp8_shared_swiglu_pre_128.?, p.Fp8SharedSwigluPre }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_lg, 0x1000, 3072, 0x2000, 12800, 256, false, false), .{.{ dk.fp8_gemm_wmma_128_f32.?, p.Fp8GemmWmmaF32 }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_lg, 0x1000, 3072, 0x2000, 12800, 256, false, true), .{.{ dk.fp8_gemm_wmma_128_bf16.?, p.Fp8GemmWmmaBf16 }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_sh, 0x1000, 5120, 0x2000, 1152, 64, true, false), .{.{ dk.fp8_gemm_wmma_64_f32.?, p.Fp8GemmWmmaF32 }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_sh, 0x1000, 5120, 0x2000, 1152, 64, false, true), .{.{ dk.fp8_gemm_wmma_64_bf16.?, p.Fp8GemmWmmaBf16 }});
    try expectPacked(dense_mod.gemmAddBf16(&dk, s, fp8_lg, 0x1000, 3072, 0x2000, 0x3000, 12800, 256), .{.{ dk.fp8_gemm_wmma_128_add_bf16.?, p.Fp8GemmWmmaAddBf16 }});
    try expectPacked(dense_mod.gemmAddBf16(&dk, s, fp8_sh, 0x1000, 5120, 0x2000, 0x3000, 1152, 64), .{.{ dk.fp8_gemm_wmma_64_add_bf16.?, p.Fp8GemmWmmaAddBf16 }});
    try expectPacked(dense_mod.swiglu(&dk, s, 0x1000, 0x2000, 1152, 0x3000, 1152, 6, 1152, 10.0), .{.{ dk.swiglu, p.DenseSwiglu }});
    // fitq_moe.hip, on EP=2 DeepSeek-V4.1 shapes (decode and prefill paths)
    const fk: fitq_experts.Kernels = .{
        .rot_quant_in = fake(&n), .rot_quant_in_route_dual = fake(&n), .rot_quant_mid = fake(&n), .decode_route = fake(&n), .prefill_route = fake(&n),
        .gateup_dec_ks4 = fake(&n), .down_dec = fake(&n), .gateup_pre = fake(&n),
        .down_pre = fake(&n), .combine = fake(&n), .combine_add = fake(&n),
    };
    const fex: @import("weights.zig").FitqExperts = .{
        .gu_streams = 0x100000, .gu_s_row = 0x110000, .gu_out_signs = 0x120000, .gu_sign_in = 0x130000,
        .down_streams = 0x140000, .down_s_row = 0x150000, .down_out_signs = 0x160000, .down_sign_in = 0x170000,
        .expert_lo = 0, .e_local = 192, .d = 5120, .inter = 2304, .unit_gu = 0.0209, .unit_down = 0.0209, .c_shift = -1.64453125,
    };
    const fsc: fitq_experts.Scratch = .{
        .cap = 128, .top_k = 6, .e_local = 192, .act_i8 = 0x200000, .act_scale = 0x210000, .act_sum = 0x220000,
        .mid = 0x230000, .down_out = 0x240000, .rows_token = 0x250000, .rows_expert = 0x260000, .slot_to_pos = 0x270000,
        .groups = 0x280000, .bounds = 0x290000, .counters = 0x2a0000,
    };
    const F = p.FitqMoe;
    try expectPacked(fitq_experts.decode(&fk, s, fex, fsc, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk.rot_quant_in, F }, .{ fk.decode_route, F }, .{ fk.gateup_dec_ks4, F }, .{ fk.rot_quant_mid, F }, .{ fk.down_dec, F }, .{ fk.combine, F },
    });
    try expectPacked(fitq_experts.prompt(&fk, s, fex, fsc, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk.rot_quant_in, F }, .{ fk.prefill_route, F }, .{ fk.gateup_pre, F }, .{ fk.rot_quant_mid, F }, .{ fk.down_pre, F }, .{ fk.combine, F },
    });
    // Pure TP=2 MoE shape (e_local=384, inter=1152)
    var fex_tp2 = fex;
    fex_tp2.e_local = 384;
    fex_tp2.inter = 1152;
    var fsc_tp2 = fsc;
    fsc_tp2.e_local = 384;
    try expectPacked(fitq_experts.decode(&fk, s, fex_tp2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk.rot_quant_in, F }, .{ fk.decode_route, F }, .{ fk.gateup_dec_ks4, F }, .{ fk.rot_quant_mid, F }, .{ fk.down_dec, F }, .{ fk.combine, F },
    });
    // Native Q4_0 grouped MoE (DSpark TP=2 shape: e_local=128, inter=1152, top_k=3)
    const q4_ex: weights.Q4Experts = .{
        .gu_data = 0x180000, .gu_scales = 0x190000, .down_data = 0x1a0000, .down_scales = 0x1b0000,
        .expert_lo = 0, .e_local = 128, .d = 5120, .inter = 1152,
    };
    try expectPacked(fitq_experts.decodeQ4(&dk, &fk, s, q4_ex, fsc, 0x1000, 5120, 0x2000, 0x3000, 4, 0x4000, 5120, 5, 3, 10.0), .{
        .{ fk.decode_route, F }, .{ dk.fp8_moe_q4_gateup.?, F }, .{ dk.fp8_moe_q4_down.?, F }, .{ fk.combine, F },
    });
    // fitq_linear.hip: native FITQ t4 (wo_b, wq_b, wo_a) + plain8 head
    const flk: fitq_linear.Kernels = .{
        .rot_q_128 = fake(&n), .rot_q_256 = fake(&n), .rmsnorm_rot_q_256 = fake(&n),
        .rot_q_1024 = fake(&n), .rot_q_1024_rope = fake(&n), .attn_merge_rope_rot1024 = fake(&n), .rot_f32_1024 = fake(&n),
        .dec_t4_f32 = fake(&n), .dec_t4_bf16 = fake(&n), .dec_t4_bf16_rope = fake(&n), .woa_dec_t4_bf16 = fake(&n), .woa_dec_t4_rot_q_b128 = fake(&n),
        .pre_t4_f32 = fake(&n), .pre_t4_bf16 = fake(&n), .pre_t4_bf16_rope = fake(&n), .woa_pre_t4_bf16 = fake(&n),
        .pre_t4_128_f32 = fake(&n), .pre_t4_128_bf16 = fake(&n), .pre_t4_128_bf16_rope = fake(&n), .woa_pre_t4_128_bf16 = fake(&n),
        .pre_t4_256_f32 = fake(&n), .pre_t4_256_bf16 = fake(&n), .pre_t4_256_bf16_rope = fake(&n), .woa_pre_t4_256_bf16 = fake(&n),
        .woa_pre_t4_128_rot_q_b128 = fake(&n), .woa_pre_t4_256_rot_q_b128 = fake(&n),
        .head_plain8 = fake(&n),
        .fq2_rot_q_b128 = fake(&n), .fq2_rmsnorm_rot_q_b128 = fake(&n),
        .fq2_woa_rot_q_b128 = fake(&n), .fq2_woa_rot_q_b128_rope = fake(&n), .fq2_attn_merge_rope_rot_b128 = fake(&n),
        .fq2_dec_fq3p5_f32 = fake(&n), .fq2_dec_fq3p5_bf16 = fake(&n), .fq2_pre_fq3p5_f32 = fake(&n), .fq2_pre_fq3p5_bf16 = fake(&n),
        .fq2_dec_fq4_f32 = fake(&n), .fq2_dec_fq4_bf16 = fake(&n), .fq2_pre_fq4_f32 = fake(&n), .fq2_pre_fq4_bf16 = fake(&n),
        .fq2_dec_fq5_f32 = fake(&n), .fq2_dec_fq5_bf16 = fake(&n), .fq2_pre_fq5_f32 = fake(&n), .fq2_pre_fq5_bf16 = fake(&n),
        .fq2_dec_fq6_f32 = fake(&n), .fq2_dec_fq6_bf16 = fake(&n), .fq2_pre_fq6_f32 = fake(&n), .fq2_pre_fq6_bf16 = fake(&n),
        .fq2_dec_fq3p5_bf16_rope = fake(&n), .fq2_pre_fq3p5_bf16_rope = fake(&n),
        .fq2_dec_fq4_bf16_rope = fake(&n), .fq2_pre_fq4_bf16_rope = fake(&n),
        .fq2_woa_dec_fq3p5_bf16 = fake(&n), .fq2_woa_pre_fq3p5_bf16 = fake(&n),
        .fq2_woa_dec_fq4_bf16 = fake(&n), .fq2_woa_pre_fq4_bf16 = fake(&n),
        .fq2_head_fq4_f32 = fake(&n), .fq2_head_fq5_f32 = fake(&n), .fq2_head_fq6_f32 = fake(&n),
        .fq2_pre128_fq3p5_f32 = fake(&n), .fq2_pre128_fq3p5_bf16 = fake(&n),
        .fq2_pre128_fq4_f32 = fake(&n), .fq2_pre128_fq4_bf16 = fake(&n),
        .fq2_pre128_fq5_f32 = fake(&n), .fq2_pre128_fq5_bf16 = fake(&n),
        .fq2_pre128_fq6_f32 = fake(&n), .fq2_pre128_fq6_bf16 = fake(&n),
        .fq2_pre256_fq3p5_f32 = fake(&n), .fq2_pre256_fq3p5_bf16 = fake(&n),
        .fq2_pre256_fq4_f32 = fake(&n), .fq2_pre256_fq4_bf16 = fake(&n),
        .fq2_pre256_fq5_f32 = fake(&n), .fq2_pre256_fq5_bf16 = fake(&n),
        .fq2_pre128_fq3p5_bf16_rope = fake(&n), .fq2_pre128_fq4_bf16_rope = fake(&n),
        .fq2_pre256_fq3p5_bf16_rope = fake(&n), .fq2_pre256_fq4_bf16_rope = fake(&n),
        .fq2_woa_pre128_fq3p5_bf16 = fake(&n), .fq2_woa_pre256_fq3p5_bf16 = fake(&n),
        .fq2_woa_pre128_fq4_bf16 = fake(&n), .fq2_woa_pre256_fq4_bf16 = fake(&n),
        .fq2_woa_pre128_fq3p5_rot_q_b128 = fake(&n), .fq2_woa_pre128_fq4_rot_q_b128 = fake(&n),
        .fq2_woa_pre256_fq4_rot_q_b128 = fake(&n),
        .fq2_shared_swiglu_rot_q_pre128_fq4 = fake(&n),
        .fq2_rot_q_row = fake(&n), .fq2_rmsnorm_rot_q_row = fake(&n),
        .fq2_pre128_row_fq3p5_f32 = fake(&n), .fq2_pre256_row_fq3p5_f32 = fake(&n),
        .fq2_pre128_row_fq4_f32 = fake(&n), .fq2_pre256_row_fq4_f32 = fake(&n),
        .fq2_pre128_row_fq4_bf16 = fake(&n), .fq2_pre256_row_fq4_bf16 = fake(&n),
        .fq2_pre128_row_fq4_bf16_rope = fake(&n), .fq2_pre256_row_fq4_bf16_rope = fake(&n),
        .fq2_pre128_row_fq5_f32 = fake(&n), .fq2_pre256_row_fq5_f32 = fake(&n),
        .fq2_shared_swiglu_rot_q_pre128_row_fq4 = fake(&n),
        .fq2_shared_swiglu_bf16_pre128_row_fq4 = fake(&n),
    };
    const flsc: fitq_linear.Scratch = .{ .cap = 128, .x_rot_cap = 64, .act_i8 = 0x300000, .act_scale = 0x310000, .act_sum = 0x320000, .x_rot = 0x330000 };
    const fl_wob: weights.Linear = .{ .k = 4096, .n = 5120, .fitq = .{ .kind = .t4, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .rot_in = 128, .rot_out = 128, .unit = 0.12, .c_shift = 28.5, .stream_bytes = 10485760 } };
    const fl_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .t4, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .rot_in = 256, .rot_out = 128, .unit = 0.12, .c_shift = 28.5, .stream_bytes = 10485760 } };
    const fl_woa_one: weights.Linear = .{ .k = 4096, .n = 1024, .fitq = .{ .kind = .t4, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .rot_in = 1024, .rot_out = 128, .unit = 0.12, .c_shift = 28.5, .stream_bytes = 2097152 } };
    const fl_woa = [_]weights.Linear{ fl_woa_one, fl_woa_one, fl_woa_one, fl_woa_one };
    const fl_head: weights.Linear = .{ .k = 5120, .n = 64640, .fitq = .{ .kind = .plain8, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0, .sign_in = 0x4000, .rot_in = 1024, .rot_out = 1, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 330956800 } };
    try expectPacked(fitq_linear.linear(&flk, s, fl_wob, flsc, 0x1000, 4096, 0x2000, 5120, 4, false, false), .{ .{ flk.rot_q_128, p.FitqRotQ }, .{ flk.dec_t4_f32, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 4, true, false), .{ .{ flk.rot_q_256, p.FitqRotQ }, .{ flk.dec_t4_bf16, p.FitqLinDecT4Bf16 } });
    try expectPacked(fitq_linear.rmsnormRot256(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 0x3000, 1280, 1e-6, 4), .{.{ flk.rmsnorm_rot_q_256.?, p.FitqRmsnormRotQ256 }});
    try expectPacked(fitq_linear.linearPreRotated(&flk, s, fl_wqb, flsc, 0x2000, 16384, 4, true, false), .{.{ flk.dec_t4_bf16, p.FitqLinDecT4Bf16 }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fl_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk.dec_t4_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fl_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 64), .{.{ flk.pre_t4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fl_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk.pre_t4_128_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    var flsc_512_r = flsc;
    flsc_512_r.cap = 512;
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fl_wqb, flsc_512_r, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 512), .{.{ flk.pre_t4_256_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.woa(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x2000, 4096, 4), .{ .{ flk.rot_q_1024, p.FitqRotQ }, .{ flk.woa_dec_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 64), .{ .{ flk.rot_q_1024_rope.?, p.FitqRotQRope }, .{ flk.woa_pre_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaFromAttnParts(&flk, s, &fl_woa, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 4096, 4), .{ .{ flk.attn_merge_rope_rot1024.?, p.FitqAttnRot1024 }, .{ flk.woa_dec_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wob, flsc, 0x1000, 4096, 0x2000, 5120, 64, false, false), .{ .{ flk.rot_q_128, p.FitqRotQ }, .{ flk.pre_t4_f32, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 64, true, false), .{ .{ flk.rot_q_256, p.FitqRotQ }, .{ flk.pre_t4_bf16, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.woa(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x2000, 4096, 64), .{ .{ flk.rot_q_1024, p.FitqRotQ }, .{ flk.woa_pre_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wob, flsc, 0x1000, 4096, 0x2000, 5120, 128, false, false), .{ .{ flk.rot_q_128, p.FitqRotQ }, .{ flk.pre_t4_128_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 128, true, false), .{ .{ flk.rot_q_256, p.FitqRotQ }, .{ flk.pre_t4_128_bf16.?, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.woa(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x2000, 4096, 128), .{ .{ flk.rot_q_1024, p.FitqRotQ }, .{ flk.woa_pre_t4_128_bf16.?, p.FitqWoaDecT4Bf16 } });
    var flsc_512 = flsc;
    flsc_512.cap = 512;
    try expectPacked(fitq_linear.linear(&flk, s, fl_wob, flsc_512, 0x1000, 4096, 0x2000, 5120, 512, false, false), .{ .{ flk.rot_q_128, p.FitqRotQ }, .{ flk.pre_t4_256_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wqb, flsc_512, 0x1000, 1280, 0x2000, 16384, 512, true, false), .{ .{ flk.rot_q_256, p.FitqRotQ }, .{ flk.pre_t4_256_bf16.?, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.woa(&flk, s, &fl_woa, flsc_512, 0x1000, 16384, 0x2000, 4096, 512), .{ .{ flk.rot_q_1024, p.FitqRotQ }, .{ flk.woa_pre_t4_256_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_head, flsc, 0x1000, 5120, 0x2000, 64640, 4, false, false), .{ .{ flk.rot_f32_1024, p.FitqRotF32 }, .{ flk.head_plain8, p.FitqHeadPlain8 } });
    // fitq2_linear.hip: FITQ 2.0.1 Block-128 (fq3p5, fq4, fq5, fq6, fused wq_b RoPE, fused 4-group wo_a, unrotated head)
    const fq2_wob: weights.Linear = .{ .k = 4096, .n = 5120, .fitq = .{ .kind = .fq3p5_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x11, .rot_in = 128, .rot_out = 128, .unit = 0.145, .c_shift = 21.0, .stream_bytes = 9175040 } };
    const fq2_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .fq4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x22, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 10485760 } };
    const fq2_wqa: weights.Linear = .{ .k = 5120, .n = 1280, .fitq = .{ .kind = .fq5_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x33, .rot_in = 128, .rot_out = 128, .unit = 0.033, .c_shift = -13.5, .stream_bytes = 4096000 } };
    const fq2_woa_one: weights.Linear = .{ .k = 4096, .n = 1024, .fitq = .{ .kind = .fq4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x44, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 2097152 } };
    const fq2_woa = [_]weights.Linear{ fq2_woa_one, fq2_woa_one, fq2_woa_one, fq2_woa_one };
    const fq2_head: weights.Linear = .{ .k = 5120, .n = 64640, .fitq = .{ .kind = .fq6_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0, .sign_in = 0x4000, .sign_in_hash = 0x55, .rot_in = 128, .rot_out = 1, .unit = 0.0355, .c_shift = -8.0, .stream_bytes = 248217600 } };
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc, 0x1000, 4096, 0x2000, 5120, 4, false, false), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_dec_fq3p5_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc, 0x1000, 4096, 0x2000, 5120, 64, false, true), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_pre_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wqa, flsc, 0x1000, 5120, 0x2000, 1280, 4, true, false), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_dec_fq5_bf16.?, p.FitqLinDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wqa, flsc, 0x1000, 5120, 0x2000, 1280, 64, true, false), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_pre_fq5_bf16.?, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.rmsnormRot256(&flk, s, fq2_wqb, flsc, 0x1000, 1280, 0x2000, 0x3000, 1280, 1e-6, 4), .{.{ flk.fq2_rmsnorm_rot_q_b128.?, p.FitqRmsnormRotQ256 }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk.fq2_dec_fq4_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 64), .{.{ flk.fq2_pre_fq4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.woa(&flk, s, &fq2_woa, flsc, 0x1000, 16384, 0x2000, 4096, 4), .{ .{ flk.fq2_woa_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_woa_dec_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fq2_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 64), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaFromAttnParts(&flk, s, &fq2_woa, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 4096, 4), .{ .{ flk.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk.fq2_woa_dec_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_head, flsc, 0x1000, 5120, 0x2000, 64640, 4, false, false), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_head_fq6_f32.?, p.FitqLinDecT4F32 } });
    // Wide long-prefill (BM=128 & BM=256) + fused sharedSwigluPreFused packing checks
    // 1. Exact Block-128 mode (fq2_prefill_row_mode = 0)
    const saved_row_mode = fitq_linear.fq2_prefill_row_mode;
    defer fitq_linear.fq2_prefill_row_mode = saved_row_mode;
    fitq_linear.fq2_prefill_row_mode = 0;
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc, 0x1000, 4096, 0x2000, 5120, 128, false, false), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc_512, 0x1000, 4096, 0x2000, 5120, 512, false, true), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk.fq2_pre128_fq4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc_512, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 512), .{.{ flk.fq2_pre128_fq4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    const fq2_sh_w1: weights.Linear = .{ .k = 5120, .n = 1152, .fitq = .{ .kind = .fq4_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x66, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 2949120 } };
    const fq2_sh_w2: weights.Linear = .{ .k = 1152, .n = 5120, .fitq = .{ .kind = .fq5_b128, .streams = 0x5000, .s_row = 0x6000, .out_signs = 0x7000, .sign_in = 0x8000, .sign_in_hash = 0x77, .rot_in = 128, .rot_out = 128, .unit = 0.033, .c_shift = -13.5, .stream_bytes = 3686400 } };
    try expectPacked(fitq_linear.sharedSwigluPreFused(&flk, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2, flsc_512, 0x9000, 0xa000, 0xb000, 0x1000, 5120, 0x2000, 5120, 512, 10.0), .{ .{ flk.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk.fq2_shared_swiglu_rot_q_pre128_fq4.?, p.Fitq2SharedSwigluPre128 }, .{ flk.fq2_pre128_fq5_f32.?, p.FitqLinPreT4F32 } });
    // 2. Pack B V8 Pure-INT32 Per-Row mode 1 (wq_b/wo_b), mode 2 (+shared.w1+w3), mode 3 (all)
    fitq_linear.fq2_prefill_row_mode = 1;
    try expectPacked(fitq_linear.linear(&flk, s, fq2_wob, flsc_512, 0x1000, 4096, 0x2000, 5120, 512, false, false), .{ .{ flk.fq2_rot_q_row.?, p.FitqRotQ }, .{ flk.fq2_pre256_row_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.rmsnormRot256(&flk, s, fq2_wqb, flsc_512, 0x1000, 1280, 0x2000, 0x3000, 1280, 1e-6, 512), .{.{ flk.fq2_rmsnorm_rot_q_row.?, p.FitqRmsnormRotQ256 }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fq2_wqb, flsc_512, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 512), .{.{ flk.fq2_pre256_row_fq4_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    fitq_linear.fq2_prefill_row_mode = 2;
    try expectPacked(fitq_linear.sharedSwigluPreFused(&flk, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2, flsc_512, 0x9000, 0xa000, 0xb000, 0x1000, 5120, 0x2000, 5120, 512, 10.0), .{ .{ flk.fq2_rot_q_row.?, p.FitqRotQ }, .{ flk.fq2_shared_swiglu_rot_q_pre128_row_fq4.?, p.Fitq2SharedSwigluPre128 }, .{ flk.fq2_pre128_fq5_f32.?, p.FitqLinPreT4F32 } });
    fitq_linear.fq2_prefill_row_mode = 3;
    try expectPacked(fitq_linear.sharedSwigluPreFused(&flk, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2, flsc_512, 0x9000, 0xa000, 0xb000, 0x1000, 5120, 0x2000, 5120, 512, 10.0), .{ .{ flk.fq2_rot_q_row.?, p.FitqRotQ }, .{ flk.fq2_shared_swiglu_bf16_pre128_row_fq4.?, p.Fitq2SharedSwigluPre128 }, .{ flk.fq2_rot_q_row.?, p.FitqRotQ }, .{ flk.fq2_pre256_row_fq5_f32.?, p.FitqLinPreT4F32 } });
    fitq_linear.fq2_prefill_row_mode = 0;
    // Wide wo_a (BM=128 & BM=256) + fused wo_a -> wo_b rot_q_b128 packing checks
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fq2_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 128), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fq2_woa, flsc_512, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 512), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre256_fq4_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaWobPreFused(&flk, s, &fq2_woa, fq2_wob, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, 0x600000, 0x700000, 5120, 128), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre128_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.woaWobPreFused(&flk, s, &fq2_woa, fq2_wob, flsc_512, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, 0x600000, 0x700000, 5120, 512), .{ .{ flk.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk.fq2_woa_pre256_fq4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    // Hybrid FITQ 1.5 Pro Apex: t4(rot_in=1024) wo_a -> fq3p5_b128 wo_b fused prefill!
    try expectPacked(fitq_linear.woaWobPreFused(&flk, s, &fl_woa, fq2_wob, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, 0x600000, 0x700000, 5120, 128), .{ .{ flk.rot_q_1024_rope.?, p.FitqRotQRope }, .{ flk.woa_pre_t4_128_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.woaWobPreFused(&flk, s, &fl_woa, fq2_wob, flsc_512, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, 0x600000, 0x700000, 5120, 512), .{ .{ flk.rot_q_1024_rope.?, p.FitqRotQRope }, .{ flk.woa_pre_t4_256_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_pre128_fq3p5_f32.?, p.FitqLinPreT4F32 } });
    // Hybrid FITQ 1.5 decode fused wo_a -> wo_b + dual MoE route/combine_add packing checks
    try expectPacked(fitq_linear.woaWobDecFromAttnParts(&flk, s, &fl_woa, fq2_wob, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 0x9000, 5120, 4), .{ .{ flk.attn_merge_rope_rot1024.?, p.FitqAttnRot1024 }, .{ flk.woa_dec_t4_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk.fq2_dec_fq3p5_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_experts.decodePrepDual(&fk, s, fex_tp2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0, .{ .sign_in = 0x5000, .act_i8 = 0x6000, .act_scale = 0x7000, .act_sum = 0x8000 }), .{.{ fk.rot_quant_in_route_dual.?, p.FitqMoeRotDual }});
    try expectPacked(fitq_experts.decodeRunPrepped(&fk, s, fex_tp2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0, true), .{ .{ fk.gateup_dec_ks4, F }, .{ fk.rot_quant_mid, F }, .{ fk.down_dec, F }, .{ fk.combine_add.?, F } });

    // Pure FITQ 2.0 (fq5p5, plain8_b128, fq6_bf16_rope, shared-in fused shared_experts, & mixed-code fitq2.moe.*)
    var flk2 = flk;
    flk2.fq2_dec_fq5p5_f32 = fake(&n);
    flk2.fq2_dec_fq5p5_bf16 = fake(&n);
    flk2.fq2_pre_fq5p5_f32 = fake(&n);
    flk2.fq2_pre_fq5p5_bf16 = fake(&n);
    flk2.fq2_pre128_fq5p5_f32 = fake(&n);
    flk2.fq2_pre128_fq5p5_bf16 = fake(&n);
    flk2.fq2_dec_fq5p5_bf16_rope = fake(&n);
    flk2.fq2_pre_fq5p5_bf16_rope = fake(&n);
    flk2.fq2_pre128_fq5p5_bf16_rope = fake(&n);
    flk2.fq2_dec_fq6_bf16_rope = fake(&n);
    flk2.fq2_pre_fq6_bf16_rope = fake(&n);
    flk2.fq2_pre128_fq6_bf16_rope = fake(&n);
    flk2.fq2_dec_plain8_f32 = fake(&n);
    flk2.fq2_dec_plain8_bf16 = fake(&n);
    flk2.fq2_pre_plain8_f32 = fake(&n);
    flk2.fq2_pre_plain8_bf16 = fake(&n);
    flk2.fq2_pre128_plain8_f32 = fake(&n);
    flk2.fq2_pre128_plain8_bf16 = fake(&n);
    flk2.fq2_pre128_plain8_add_bf16 = fake(&n);
    flk2.fq2_dec_plain8_bf16_rope = fake(&n);
    flk2.fq2_pre_plain8_bf16_rope = fake(&n);
    flk2.fq2_pre128_plain8_bf16_rope = fake(&n);
    flk2.fq2_woa_dec_plain8_bf16 = fake(&n);
    flk2.fq2_woa_dec_plain8_rot_q_b128 = fake(&n);
    flk2.fq2_woa_pre_plain8_bf16 = fake(&n);
    flk2.fq2_woa_pre128_plain8_bf16 = fake(&n);
    flk2.fq2_woa_pre128_plain8_rot_q_b128 = fake(&n);
    flk2.fq2_head_plain8_f32 = fake(&n);
    flk2.fq2_dec_small2_fq4 = fake(&n);
    flk2.fq2_unrot_swiglu_rot_q_b128 = fake(&n);
    flk2.fq2_pre128_row_fq5p5_bf16_rope = fake(&n);
    flk2.fq2_pre256_row_fq5p5_bf16_rope = fake(&n);
    flk2.fq2_pre128_row_fq6_f32 = fake(&n);
    flk2.fq2_pre256_row_fq6_f32 = fake(&n);
    flk2.fq2_pre128_row_fq6_bf16_rope = fake(&n);
    flk2.fq2_pre256_row_fq6_bf16_rope = fake(&n);
    flk2.fq2_pre128_row_plain8_f32 = fake(&n);
    flk2.fq2_pre256_row_plain8_f32 = fake(&n);
    flk2.fq2_pre128_row_plain8_bf16 = fake(&n);
    flk2.fq2_pre256_row_plain8_bf16 = fake(&n);
    flk2.fq2_pre128_row_plain8_bf16_rope = fake(&n);
    flk2.fq2_pre256_row_plain8_bf16_rope = fake(&n);

    const fq2_5p5_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .fq5p5_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x88, .rot_in = 128, .rot_out = 128, .unit = 0.03854, .c_shift = -30.5, .stream_bytes = 14417920 } };
    const fq2_6_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .fq6_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x89, .rot_in = 128, .rot_out = 128, .unit = 0.0355, .c_shift = -8.0, .stream_bytes = 15728640 } };
    const fq2_p8_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8a, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 20971520 } };
    const fq2_p8_wob: weights.Linear = .{ .k = 4096, .n = 5120, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8b, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 20971520 } };
    const fq2_p8_woa_one: weights.Linear = .{ .k = 4096, .n = 1024, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8c, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 4194304 } };
    const fq2_p8_woa = [_]weights.Linear{ fq2_p8_woa_one, fq2_p8_woa_one, fq2_p8_woa_one, fq2_p8_woa_one };
    const fq2_p8_head: weights.Linear = .{ .k = 5120, .n = 64640, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0, .sign_in = 0x4000, .sign_in_hash = 0x8d, .rot_in = 128, .rot_out = 1, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 330956800 } };

    try expectPacked(fitq_linear.linear(&flk2, s, fq2_5p5_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 4, true, false), .{ .{ flk2.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk2.fq2_dec_fq5p5_bf16.?, p.FitqLinDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk2, s, fq2_5p5_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 128, true, false), .{ .{ flk2.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk2.fq2_pre128_fq5p5_bf16.?, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_5p5_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk2.fq2_dec_fq5p5_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_5p5_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk2.fq2_pre128_fq5p5_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_6_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk2.fq2_dec_fq6_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_6_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk2.fq2_pre128_fq6_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_p8_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk2.fq2_dec_plain8_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_p8_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 128), .{.{ flk2.fq2_pre128_plain8_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linear(&flk2, s, fq2_p8_wob, flsc, 0x1000, 4096, 0x2000, 5120, 4, false, false), .{ .{ flk2.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk2.fq2_dec_plain8_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk2, s, fq2_p8_wob, flsc, 0x1000, 4096, 0x2000, 5120, 128, false, false), .{ .{ flk2.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk2.fq2_pre128_plain8_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.woaFromAttnParts(&flk2, s, &fq2_p8_woa, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 4096, 4), .{ .{ flk2.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk2.fq2_woa_dec_plain8_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaWobDecFromAttnParts(&flk2, s, &fq2_p8_woa, fq2_p8_wob, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 0x9000, 5120, 4), .{ .{ flk2.fq2_attn_merge_rope_rot_b128.?, p.FitqAttnRot1024 }, .{ flk2.fq2_woa_dec_plain8_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk2.fq2_dec_plain8_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.woaInvRope(&flk2, s, &fq2_p8_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 128), .{ .{ flk2.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk2.fq2_woa_pre128_plain8_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaWobPreFused(&flk2, s, &fq2_p8_woa, fq2_p8_wob, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, true, 0x600000, 0x700000, 5120, 128), .{ .{ flk2.fq2_woa_rot_q_b128_rope.?, p.FitqRotQRope }, .{ flk2.fq2_woa_pre128_plain8_rot_q_b128.?, p.Fitq2WoaRotQ }, .{ flk2.fq2_pre128_plain8_f32.?, p.FitqLinPreT4F32 } });
    const fq2_p8_eng: weights.Linear = .{ .k = 3072, .n = 12800, .fitq = .{ .kind = .plain8_b128, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .sign_in_hash = 0x8e, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 39321600 } };
    try expectPacked(fitq_linear.gemmAddBf16(&flk2, s, fq2_p8_eng, flsc, 0x1000, 3072, 0x2000, 0x3000, 12800, 128), .{ .{ flk2.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk2.fq2_pre128_plain8_add_bf16.?, p.FitqLinPreAddBf16 } });
    try expectPacked(fitq_linear.linear(&flk2, s, fq2_p8_head, flsc, 0x1000, 5120, 0x2000, 64640, 4, false, false), .{ .{ flk2.fq2_rot_q_b128.?, p.FitqRotQ }, .{ flk2.fq2_head_plain8_f32.?, p.FitqLinDecT4F32 } });
    // Pure FITQ 2.0 V8 per-row prefill packing checks (fq5p5, fq6, plain8)
    fitq_linear.fq2_prefill_row_mode = 1;
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_5p5_wqb, flsc_512, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 512), .{.{ flk2.fq2_pre256_row_fq5p5_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_6_wqb, flsc_512, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 512), .{.{ flk2.fq2_pre256_row_fq6_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk2, s, fq2_p8_wqb, flsc_512, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 512), .{.{ flk2.fq2_pre256_row_plain8_bf16_rope.?, p.FitqLinPreT4Bf16Rope }});
    try expectPacked(fitq_linear.linear(&flk2, s, fq2_p8_wob, flsc_512, 0x1000, 4096, 0x2000, 5120, 512, false, false), .{ .{ flk2.fq2_rot_q_row.?, p.FitqRotQ }, .{ flk2.fq2_pre256_row_plain8_f32.?, p.FitqLinPreT4F32 } });
    fitq_linear.fq2_prefill_row_mode = 0;

    const fq2_sh_w2_4: weights.Linear = .{ .k = 1152, .n = 5120, .fitq = .{ .kind = .fq4_b128, .streams = 0x5000, .s_row = 0x6000, .out_signs = 0x7000, .sign_in = 0x8000, .sign_in_hash = 0x78, .rot_in = 128, .rot_out = 128, .unit = 0.120, .c_shift = 28.5, .stream_bytes = 2949120 } };
    try expectPacked(fitq_linear.sharedSwigluFusedWithIn(&flk2, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2_4, flsc, .{ .act_i8 = 0xa000, .act_scale = 0xb000, .act_sum = 0xc000 }, 0x2000, 5120, 4, 10.0, false), .{ .{ flk2.fq2_dec_small2_fq4.?, p.Fitq2DecSmall2 }, .{ flk2.fq2_unrot_swiglu_rot_q_b128.?, p.Fitq2UnrotSwigluRotQ }, .{ flk2.fq2_dec_fq4_f32.?, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.sharedSwigluPreW13WithIn(&flk2, s, fq2_sh_w1, fq2_sh_w1, fq2_sh_w2_4, .{ .act_i8 = 0xa000, .act_scale = 0xb000, .act_sum = 0xc000 }, 0x9000, 0xa000, 128, 10.0), .{.{ flk2.fq2_shared_swiglu_rot_q_pre128_fq4.?, p.Fitq2SharedSwigluPre128 }});
    try expectPacked(fitq_linear.sharedSwigluPreW2Finish(&flk2, s, fq2_sh_w1, fq2_sh_w2_4, flsc, 0x9000, 0xa000, 0x2000, 5120, 128, true), .{.{ flk2.fq2_pre128_fq4_f32.?, p.FitqLinPreT4F32 }});

    var fk2 = fk;
    fk2.fq2_rot_in = fake(&n);
    fk2.fq2_rot_in_route = fake(&n);
    fk2.fq2_rot_mid = fake(&n);
    fk2.fq2_dec_route = fake(&n);
    fk2.fq2_pre_route = fake(&n);
    fk2.fq2_gateup_dec = fake(&n);
    fk2.fq2_down_dec = fake(&n);
    fk2.fq2_gateup_pre = fake(&n);
    fk2.fq2_down_pre = fake(&n);
    fk2.fq2_down_pre_bf16 = fake(&n);
    fk2.fq2_combine = fake(&n);
    fk2.fq2_combine_add = fake(&n);
    fk2.fq2_combine_bf16 = fake(&n);
    var fex_fq2 = fex_tp2;
    fex_fq2.desc = 0x190000;
    fex_fq2.gu_sign_in_hash = 0x66;
    const F2 = p.Fitq2Moe;
    try expectPacked(fitq_experts.decode(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk2.fq2_rot_in_route.?, F2 }, .{ fk2.fq2_gateup_dec.?, F2 }, .{ fk2.fq2_rot_mid.?, F2 }, .{ fk2.fq2_down_dec.?, F2 }, .{ fk2.fq2_combine.?, F2 },
    });
    try expectPacked(fitq_experts.decodeFq2Prep(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk2.fq2_rot_in_route.?, F2 },
    });
    try expectPacked(fitq_experts.decodeFq2RunPrepped(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0, true), .{
        .{ fk2.fq2_gateup_dec.?, F2 }, .{ fk2.fq2_rot_mid.?, F2 }, .{ fk2.fq2_down_dec.?, F2 }, .{ fk2.fq2_combine_add.?, F2 },
    });
    const saved_bf16 = fitq_experts.prefill_down_bf16;
    defer fitq_experts.prefill_down_bf16 = saved_bf16;
    fitq_experts.prefill_down_bf16 = false;
    try expectPacked(fitq_experts.prompt(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk2.fq2_rot_in.?, F2 }, .{ fk2.fq2_pre_route.?, F2 }, .{ fk2.fq2_gateup_pre.?, F2 }, .{ fk2.fq2_rot_mid.?, F2 }, .{ fk2.fq2_down_pre.?, F2 }, .{ fk2.fq2_combine.?, F2 },
    });
    fitq_experts.prefill_down_bf16 = true;
    try expectPacked(fitq_experts.prompt(&fk2, s, fex_fq2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk2.fq2_rot_in.?, F2 }, .{ fk2.fq2_pre_route.?, F2 }, .{ fk2.fq2_gateup_pre.?, F2 }, .{ fk2.fq2_rot_mid.?, F2 }, .{ fk2.fq2_down_pre_bf16.?, F2 }, .{ fk2.fq2_combine_bf16.?, F2 },
    });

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
