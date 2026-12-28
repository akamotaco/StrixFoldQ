#!/usr/bin/env python3
"""Build Pure FITQ 2.0 3.25bpw Unbound v2 sidecar overrides (`rank0of2-fitq2-325-unbound.bin`,
`rank1of2-fitq2-325-unbound.bin`) in TFDSRK01 format for StrixFold (`TF_DS_WEIGHT_OVERRIDE`).

Zero modification to Stock `rank{0,1}of2-fitq2-325.bin`, 0 MiB extra VRAM, 0.00% runtime speed overhead!

Architecture (2 steps):
  1. `--extract`: Run on cluster nodes (node0 & node1) against Stock `rank{0,1}of2-fitq2-325.bin` to
     stream ONLY the touched slices (~4.8 GiB/rank: 29x gate.bias, 27x wo_b metadata/signs,
     29x shared_experts.w2 metadata/signs, and 29x64 touched routed experts' desc/s_row/signs/down_streams)
     to the RTX PRO 6000 workstation.
  2. `--build`: Run on RTX PRO 6000 (CUDA PyTorch + `fitq2`) to apply exact Unbound v2 edits:
       - `ffn.gate.bias` (29L): exact FP32 `base + gate_bias_delta`.
       - `attn.wo_b` (27L): original lossless FP8 + `hin_grams` + Stage-1 & Stage-2 Unbound v2 delta,
         quantized to each layer's EXACT `fitq2-325` format (`fq6` via Two-Sided Kronecker LDLQ
         `beta=2000`, or `plain8` via one-sided LDLQ + refit_row_scales).
       - `ffn.shared_experts.w2` (29L): original lossless FP8 + `hin_grams` + Stage-1 & Stage-2 delta,
         quantized to exact `fitq2-325` format (`fq4` via Two-Sided Kronecker LDLQ `beta=2000`).
       - Routed experts `ffn.fitq2.down_*` (29L x 64 experts): dequantize exact full `(5120, 2304)`
         expert from rank0+rank1 packed FITQ 2.0 streams -> apply exact Stage-1 `make_stage1_target`
         -> re-quantize at exact original `dn_code` (`fq2p5..fq4`) via Two-Sided Kronecker LDLQ
         (`Hop = I_5120 + beta * B_rot^T @ B_rot`, `H_in = I_2304`), preserving exact `down_sign_in`,
         `down_out_signs`, `dn_code`, and `dn_word_off` -> emit variable-offset byte-range patches
         (`down_streams|patch_offs`/`patch_lens`/`patch_data`) + `down_s_row|patch_ids`/`patch_data`
         + `desc|patch_ids`/`patch_data`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

# Match build_fitq2_cache.py / fitq2_moe.hip canonical code tables
MOE_ID_TO_CODE: dict[int, tuple[str, int, float]] = {
    1:  ("fq0p75", 6,  1.0),
    2:  ("fq1",    8,  7.5),
    3:  ("fq1p25", 10, 15.0),
    4:  ("fq1p5",  12, 15.0),
    5:  ("fq1p75", 14, 15.0),
    6:  ("fq2",    16, 22.5),
    7:  ("fq2p5",  20, 22.5),
    8:  ("fq3",    24, 19.0),
    9:  ("fq3p5",  28, 21.0),
    10: ("fq4",    32, 28.5),
}

LINEAR_KIND_INFO: dict[int, tuple[str, int, float]] = {
    2: ("fq3p5",  28, 21.0),
    3: ("fq4",    32, 28.5),
    4: ("fq5",    40, -13.5),
    5: ("fq6",    48, -8.0),
    6: ("fq5p5",  44, -30.5),
    7: ("plain8", 64, 0.0),
}

DTYPE_BYTES = {
    "bfloat16": 2, "float16": 2, "float32": 4,
    "int16": 2, "int32": 4, "int64": 8,
    "int8": 1, "uint8": 1, "float8_e4m3fn": 1,
}


class TfdsrkReader:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        self.f.seek(0, 2)
        sz = self.f.tell()
        self.f.seek(sz - 16)
        at, magic = struct.unpack("<Q8s", self.f.read(16))
        if magic != b"TFDSRK01":
            raise ValueError(f"{path}: bad magic {magic!r}")
        self.f.seek(at)
        rows = json.loads(self.f.read(sz - 16 - at))
        self.index: dict[str, tuple[str, list[int], int, int]] = {
            r[0]: (r[1], r[2], int(r[3]), int(r[4])) for r in rows
        }

    def close(self) -> None:
        self.f.close()

    def read_bytes(self, key: str) -> bytes:
        _, _, off, nbytes = self.index[key]
        self.f.seek(off)
        data = self.f.read(nbytes)
        if len(data) != nbytes:
            raise EOFError(f"{self.path}: short read on {key}")
        return data

    def read_slice(self, key: str, rel_off: int, nbytes: int) -> bytes:
        _, _, off, total = self.index[key]
        if rel_off < 0 or rel_off + nbytes > total:
            raise ValueError(f"{key}: slice [{rel_off}..+{nbytes}) out of {total}")
        self.f.seek(off + rel_off)
        data = self.f.read(nbytes)
        if len(data) != nbytes:
            raise EOFError(f"{self.path}: short slice read on {key}")
        return data


class TfdsrkWriter:
    def __init__(self, target):
        self._owned = isinstance(target, (str, Path))
        if self._owned:
            p = Path(target)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(p, "wb")
        else:
            self.f = target
        self.offset = 0
        self.index: list[list] = []

    def add(self, key: str, dtype: str, shape: list[int], data: bytes | bytearray | memoryview) -> None:
        n = DTYPE_BYTES[dtype]
        for d in shape:
            n *= int(d)
        if len(data) != n:
            raise ValueError(f"{key}: expected {n} bytes for {dtype}{shape}, got {len(data)}")
        self.f.write(data)
        self.index.append([key, dtype, [int(d) for d in shape], self.offset, n])
        self.offset += n

    def close(self) -> int:
        idx_off = self.offset
        jb = json.dumps(self.index, separators=(",", ":")).encode("utf-8")
        self.f.write(jb)
        self.f.write(struct.pack("<Q8s", idx_off, b"TFDSRK01"))
        self.f.flush()
        total = idx_off + len(jb) + 16
        if self._owned:
            self.f.close()
        return total


def cmd_extract(args: argparse.Namespace) -> None:
    """Stream touched base slices from Stock rank{0,1}of2-fitq2-325.bin into a compact TFDSRK01 extract."""
    with open(args.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)
    rank = int(args.rank)
    wob_col_tag = "(0, 4096)" if rank == 0 else "(4096, 8192)"
    sh_col_tag = "(0, 1152)" if rank == 0 else "(1152, 2304)"
    nt_d, ht_i = 5120 // 16, 1152 // 16  # 320, 72

    rd = TfdsrkReader(Path(args.rank_cache))
    out_stream = sys.stdout.buffer if args.out == "-" else Path(args.out)
    wr = TfdsrkWriter(out_stream)

    for l_str in sorted(plan.keys(), key=int):
        li = int(l_str)
        info = plan[l_str]
        if info["gb"]:
            k = f"layers.{li}.ffn.gate.bias|torch.float32"
            wr.add(k, "float32", [384], rd.read_bytes(k))
        if info["wob"]:
            for part, dt, shp in [
                ("fitq_meta_i32", "int32", [5]),
                ("fitq_meta_f32", "float32", [2]),
                ("fitq_sign_in", "uint8", [512]),
                ("fitq_out_signs", "uint8", [640]),
            ]:
                k = f"layers.{li}.attn.wo_b|None|{wob_col_tag}|{part}"
                wr.add(k, dt, shp, rd.read_bytes(k))
        if info["sh"]:
            for part, dt, shp in [
                ("fitq_meta_i32", "int32", [5]),
                ("fitq_meta_f32", "float32", [2]),
                ("fitq_sign_in", "uint8", [144]),
                ("fitq_out_signs", "uint8", [640]),
            ]:
                k = f"layers.{li}.ffn.shared_experts.w2|None|{sh_col_tag}|{part}"
                wr.add(k, dt, shp, rd.read_bytes(k))
        exps = [int(e) for e in info["experts"]]
        if exps:
            p = f"layers.{li}.ffn.fitq2"
            desc_all = rd.read_bytes(f"{p}.desc|None")
            sr_all = rd.read_bytes(f"{p}.down_s_row|None")
            os_all = rd.read_bytes(f"{p}.down_out_signs|None")
            si_all = rd.read_bytes(f"{p}.down_sign_in|None")

            desc_sel = bytearray()
            sr_sel = bytearray()
            os_sel = bytearray()
            si_sel = bytearray()
            offs_lens = bytearray()
            st_chunks = bytearray()

            for e in exps:
                d_e = desc_all[e * 40 : (e + 1) * 40]
                gu_o, dn_o, gu_u, dn_u, gc, dc, gi, di = struct.unpack("<QQffffII", d_e)
                _, dw, _ = MOE_ID_TO_CODE[di]
                seg_off = dn_o * 4
                seg_len = nt_d * ht_i * dw * 4
                offs_lens.extend(struct.pack("<2q", seg_off, seg_len))
                desc_sel.extend(d_e)
                sr_sel.extend(sr_all[e * 5120 * 4 : (e + 1) * 5120 * 4])
                os_sel.extend(os_all[e * 640 : (e + 1) * 640])
                si_sel.extend(si_all[e * 144 : (e + 1) * 144])
                st_chunks.extend(rd.read_slice(f"{p}.down_streams|None", seg_off, seg_len))

            n_e = len(exps)
            wr.add(f"{p}.desc_sel", "uint8", [n_e, 40], desc_sel)
            wr.add(f"{p}.dn_s_row_sel", "float32", [n_e, 5120], sr_sel)
            wr.add(f"{p}.dn_out_signs_sel", "uint8", [n_e, 640], os_sel)
            wr.add(f"{p}.dn_sign_in_sel", "uint8", [n_e, 144], si_sel)
            wr.add(f"{p}.dn_offs_lens", "int64", [n_e, 2], offs_lens)
            wr.add(f"{p}.dn_streams_sel", "uint8", [len(st_chunks)], st_chunks)

    total = wr.close()
    rd.close()
    print(f"[extract rank={rank}] wrote {total / (1<<30):.2f} GiB ({len(wr.index)} entries)", file=sys.stderr)


def cmd_build(args: argparse.Namespace) -> None:
    """Quantize Unbound v2 edits on CUDA GPU and emit Pure FITQ 2.0 TP=2 sidecars."""
    import numpy as np
    sys.path.insert(0, str(args.fitq2_dir))
    sys.path.insert(0, str(args.fitq15_work))

    import torch
    from safetensors import safe_open

    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.rounding import proxy_error
    from fitq.convert.twosided import Item, round_items
    from fitq.format.codes import CodeChoice
    from fitq.format.hadamard import RHT, rotate_hessian, rotate_weight, unrotate_weight
    from fitq.format.header import (
        check_and_pack_split_streams,
        check_and_pack_streams,
        dequant_packed,
        rht_from_signs,
        split_streams_to_states,
        streams_to_states,
        unpack_signs,
        untile,
    )
    from quantize_fitq15 import HinStore, RankNonExpReader, load_hf_attn_fp8
    from quantize_unbound_56 import (
        eval_metrics,
        make_stage1_target,
        orthonormalize_rows,
        rotate_basis_rows,
    )

    t_all = time.time()
    device = torch.device("cuda:0")
    I_5120 = torch.eye(5120, device=device, dtype=torch.float64)
    I_2304 = torch.eye(2304, device=device, dtype=torch.float32)

    work15 = Path(args.fitq15_work)
    hin = HinStore(work15 / "hin_grams")
    r0_fp8 = RankNonExpReader(work15 / "weights" / "from_ranks" / "rank0_nonexp.bin")
    r1_fp8 = RankNonExpReader(work15 / "weights" / "from_ranks" / "rank1_nonexp.bin")

    ov: dict[str, torch.Tensor] = {}
    with safe_open(str(args.overlay), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            ov[k] = sf.get_tensor(k)

    with open(args.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    ex0 = TfdsrkReader(Path(args.extract_r0))
    ex1 = TfdsrkReader(Path(args.extract_r1))
    wr0 = TfdsrkWriter(Path(args.out_r0))
    wr1 = TfdsrkWriter(Path(args.out_r1))

    code_cache: dict[str, CodeChoice] = {}

    def get_code(cname: str) -> CodeChoice:
        c = code_cache.get(cname)
        if c is None:
            c = CodeChoice(cname, "1x")
            code_cache[cname] = c
        return c

    def pack_states_om(name: str, cname: str, states: torch.Tensor, n: int, k: int) -> np.ndarray:
        cc = get_code(cname)
        if getattr(cc.pm, "is_split", False):
            words = check_and_pack_split_streams(name, states, cc, n, k)
        else:
            words = check_and_pack_streams(name, states, cc.L, cc.kS, cc.V, n, k)
        w_words = words.shape[-1]
        return np.ascontiguousarray(words, dtype="<u4").reshape(n // 16, k // 16, w_words)

    def write_fitq_linear_tp2_kshard(
        prefix: str,
        kind_id: int,
        unit: float,
        c_shift: float,
        st_om: np.ndarray,  # [N/16, K/16, W] uint32
        s_row: np.ndarray,  # [N] float32
        si_r0: bytes,
        si_r1: bytes,
        os_bytes: bytes,
        n: int,
        k_full: int,
    ) -> None:
        k_half = k_full // 2
        ht = k_half // 16
        meta_i32 = struct.pack("<5i", kind_id, n, k_half, 128, 128)
        meta_f32 = struct.pack("<2f", float(unit), float(c_shift))
        sr_bytes = np.ascontiguousarray(s_row, dtype="<f4").tobytes()
        for r, wr, si_b, ctag in [
            (0, wr0, si_r0, f"(0, {k_half})"),
            (1, wr1, si_r1, f"({k_half}, {k_full})"),
        ]:
            part_st = np.ascontiguousarray(st_om[:, r * ht : (r + 1) * ht, :]).tobytes()
            base = f"{prefix}|None|{ctag}"
            wr.add(f"{base}|fitq_meta_i32", "int32", [5], meta_i32)
            wr.add(f"{base}|fitq_meta_f32", "float32", [2], meta_f32)
            wr.add(f"{base}|fitq_streams", "uint8", [len(part_st)], part_st)
            wr.add(f"{base}|fitq_s_row", "float32", [n], sr_bytes)
            wr.add(f"{base}|fitq_out_signs", "uint8", [len(os_bytes)], os_bytes)
            wr.add(f"{base}|fitq_sign_in", "uint8", [len(si_b)], si_b)

    stats: dict[str, list] = {"wob": [], "sh": [], "routed": []}
    layers_sorted = sorted(plan.keys(), key=int)
    if args.only_layer >= 0:
        layers_sorted = [str(args.only_layer)]

    for l_str in layers_sorted:
        li = int(l_str)
        info = plan[l_str]
        lp = f"L{li}"
        B = ov[f"{lp}.B"].to(device=device, dtype=torch.float32) if f"{lp}.B" in ov else None
        s_attn = ov[f"{lp}.s_attn"].to(device=device, dtype=torch.float32) if f"{lp}.s_attn" in ov else None
        s_sh = ov[f"{lp}.s_shared"].to(device=device, dtype=torch.float32) if f"{lp}.s_shared" in ov else None
        s_rt = ov[f"{lp}.s_routed"].to(device=device, dtype=torch.float32) if f"{lp}.s_routed" in ov else None

        # ------------------------------------------------------------------
        # 1) ffn.gate.bias (exact FP32 add)
        # ------------------------------------------------------------------
        if info["gb"]:
            k_gb = f"layers.{li}.ffn.gate.bias|torch.float32"
            gb0 = np.frombuffer(ex0.read_bytes(k_gb), dtype="<f4").copy()
            gb1 = np.frombuffer(ex1.read_bytes(k_gb), dtype="<f4").copy()
            delta = ov[f"{lp}.gate_bias_delta"].numpy().astype("<f4")
            wr0.add(k_gb, "float32", [384], (gb0 + delta).tobytes())
            wr1.add(k_gb, "float32", [384], (gb1 + delta).tobytes())

        # ------------------------------------------------------------------
        # 2) attn.wo_b (exact match to fitq2-325 kind: fq6 or plain8)
        # ------------------------------------------------------------------
        if info["wob"]:
            k_mi0 = f"layers.{li}.attn.wo_b|None|(0, 4096)|fitq_meta_i32"
            kind_id = struct.unpack("<5i", ex0.read_bytes(k_mi0))[0]
            cname, _, c_shift = LINEAR_KIND_INFO[kind_id]
            si0 = ex0.read_bytes(f"layers.{li}.attn.wo_b|None|(0, 4096)|fitq_sign_in")
            si1 = ex1.read_bytes(f"layers.{li}.attn.wo_b|None|(4096, 8192)|fitq_sign_in")
            os_b = ex0.read_bytes(f"layers.{li}.attn.wo_b|None|(0, 4096)|fitq_out_signs")

            W0 = load_hf_attn_fp8(li, "wo_b", device)
            do_s1 = (B is not None and s_attn is not None and float(s_attn.max().item()) > 0.0)
            do_s2 = f"{lp}.wob_U" in ov
            Wt, d1n = make_stage1_target(W0, B, s_attn) if do_s1 else (W0.clone(), 0.0)
            D2, Q2, d2n = None, None, 0.0
            if do_s2:
                U2 = ov[f"{lp}.wob_U"].to(device=device, dtype=torch.float32)
                V2 = ov[f"{lp}.wob_V"].to(device=device, dtype=torch.float32)
                D2 = U2 @ V2
                d2n = float(torch.linalg.norm(D2.double()).item())
                Wt = (Wt + D2).contiguous()
                Q2 = orthonormalize_rows(U2.T)

            H = hin.load_sym(f"layers.{li}.attn.wo_b.in", device)
            neg_in = unpack_signs(np.frombuffer(si0 + si1, dtype=np.uint8), 8192, "wo_b.in")
            neg_out = unpack_signs(np.frombuffer(os_b, dtype=np.uint8), 5120, "wo_b.out")
            U = rht_from_signs(8192, 128, neg_in, device)
            V = rht_from_signs(5120, 128, neg_out, device)

            t0 = time.time()
            Wq = rotate_weight(Wt, U, V).contiguous()
            Hq = rotate_hessian(H, U).contiguous()
            if kind_id == 7:  # plain8
                qtz = Plain8Quantizer(f"L{li}.wo_b", fp32_scales=True)
                res = round_items([Item(name="wob", W=Wq, H=Hq, q=qtz, Hop=None, consume_w=False)], damp=0.01, lazy=128)["wob"]
                Q_orig = unrotate_weight(res.Q, U, V)
                u8 = qtz._u8.cpu().numpy().astype(np.uint8)
                q_s8 = np.bitwise_xor(u8, np.uint8(0x80))
                st_om = np.ascontiguousarray(
                    q_s8.reshape(5120 // 16, 16, 8192 // 16, 16).transpose(0, 2, 1, 3)
                ).view("<u4").reshape(5120 // 16, 8192 // 16, 64)
                s_row = res.s.float().reshape(5120).cpu().numpy()
                unit = 1.0
            else:  # fq6 (Two-Sided Kronecker LDLQ)
                b_parts = []
                if do_s1:
                    b_parts.append(rotate_basis_rows(B, V))
                if do_s2:
                    b_parts.append(rotate_basis_rows(Q2, V))
                Ball_rot = orthonormalize_rows(torch.cat(b_parts, dim=0))
                Hop = (I_5120 + float(args.beta) * (Ball_rot.double().T @ Ball_rot.double())).contiguous()
                cc = get_code(cname)
                qtz = cc.quantizer(f"L{li}.wo_b", fp32_scales=True, srow_refit=True)
                res = round_items([Item(name="wob", W=Wq, H=Hq, q=qtz, Hop=Hop, consume_w=False)], damp=0.01, lazy=128)["wob"]
                Q_orig = unrotate_weight(res.Q, U, V)
                st_om = pack_states_om(f"L{li}.wo_b", cname, res.states, 5120, 8192)
                s_row = res.s.float().reshape(5120).cpu().numpy()
                unit = float(cc.unit)
                del Hop, Ball_rot

            p1 = float(proxy_error(Wt, Q_orig, H))
            sqnr = -10.0 * math.log10(max(p1, 1e-12))
            m = eval_metrics(Q_orig, Wt, W0, H, B if do_s1 else None, s_attn if do_s1 else None, d1n, D2, Q2, d2n)
            m.update({"layer": li, "code": cname, "sqnr_db": sqnr, "sec": time.time() - t0})
            stats["wob"].append(m)
            write_fitq_linear_tp2_kshard(
                f"layers.{li}.attn.wo_b", kind_id, unit, c_shift, st_om, s_row, si0, si1, os_b, 5120, 8192
            )
            print(
                f"  L{li:02d} wo_b  ({cname:6s} {m['sec']:4.1f}s): sqnr={sqnr:5.2f}dB | "
                f"H-ret s1={m['ret_s1_h']:6.2f}% s2={m['ret_s2_h']:6.2f}% | orth={m['orth_noise']:.4f}",
                flush=True,
            )
            del W0, Wt, Wq, H, Hq, Q_orig, res, st_om
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 3) ffn.shared_experts.w2 (exact match to fitq2-325 kind: fq4)
        # ------------------------------------------------------------------
        if info["sh"]:
            k_mi0 = f"layers.{li}.ffn.shared_experts.w2|None|(0, 1152)|fitq_meta_i32"
            kind_id = struct.unpack("<5i", ex0.read_bytes(k_mi0))[0]
            cname, _, c_shift = LINEAR_KIND_INFO[kind_id]
            si0 = ex0.read_bytes(f"layers.{li}.ffn.shared_experts.w2|None|(0, 1152)|fitq_sign_in")
            si1 = ex1.read_bytes(f"layers.{li}.ffn.shared_experts.w2|None|(1152, 2304)|fitq_sign_in")
            os_b = ex0.read_bytes(f"layers.{li}.ffn.shared_experts.w2|None|(0, 1152)|fitq_out_signs")

            w0 = r0_fp8.read_fp8_dequant(f"layers.{li}.ffn.shared_experts.w2|None|(0, 1152)", device)
            w1 = r1_fp8.read_fp8_dequant(f"layers.{li}.ffn.shared_experts.w2|None|(1152, 2304)", device)
            W0 = torch.cat([w0, w1], dim=1).contiguous()
            del w0, w1
            do_s1 = (B is not None and s_sh is not None and float(s_sh.max().item()) > 0.0)
            do_s2 = f"{lp}.sh_U" in ov
            Wt, d1n = make_stage1_target(W0, B, s_sh) if do_s1 else (W0.clone(), 0.0)
            D2, Q2, d2n = None, None, 0.0
            if do_s2:
                U2 = ov[f"{lp}.sh_U"].to(device=device, dtype=torch.float32)
                V2 = ov[f"{lp}.sh_V"].to(device=device, dtype=torch.float32)
                D2 = U2 @ V2
                d2n = float(torch.linalg.norm(D2.double()).item())
                Wt = (Wt + D2).contiguous()
                Q2 = orthonormalize_rows(U2.T)

            H = hin.load_sym(f"layers.{li}.ffn.shared_w2.in", device)
            neg_in = unpack_signs(np.frombuffer(si0 + si1, dtype=np.uint8), 2304, "sh_w2.in")
            neg_out = unpack_signs(np.frombuffer(os_b, dtype=np.uint8), 5120, "sh_w2.out")
            U = rht_from_signs(2304, 128, neg_in, device)
            V = rht_from_signs(5120, 128, neg_out, device)

            t0 = time.time()
            Wq = rotate_weight(Wt, U, V).contiguous()
            Hq = rotate_hessian(H, U).contiguous()
            b_parts = []
            if do_s1:
                b_parts.append(rotate_basis_rows(B, V))
            if do_s2:
                b_parts.append(rotate_basis_rows(Q2, V))
            Ball_rot = orthonormalize_rows(torch.cat(b_parts, dim=0))
            Hop = (I_5120 + float(args.beta) * (Ball_rot.double().T @ Ball_rot.double())).contiguous()
            cc = get_code(cname)
            qtz = cc.quantizer(f"L{li}.sh_w2", fp32_scales=True, srow_refit=True)
            res = round_items([Item(name="sh", W=Wq, H=Hq, q=qtz, Hop=Hop, consume_w=False)], damp=0.01, lazy=128)["sh"]
            Q_orig = unrotate_weight(res.Q, U, V)
            st_om = pack_states_om(f"L{li}.sh_w2", cname, res.states, 5120, 2304)
            s_row = res.s.float().reshape(5120).cpu().numpy()

            p1 = float(proxy_error(Wt, Q_orig, H))
            sqnr = -10.0 * math.log10(max(p1, 1e-12))
            m = eval_metrics(Q_orig, Wt, W0, H, B if do_s1 else None, s_sh if do_s1 else None, d1n, D2, Q2, d2n)
            m.update({"layer": li, "code": cname, "sqnr_db": sqnr, "sec": time.time() - t0})
            stats["sh"].append(m)
            write_fitq_linear_tp2_kshard(
                f"layers.{li}.ffn.shared_experts.w2", kind_id, float(cc.unit), c_shift, st_om, s_row, si0, si1, os_b, 5120, 2304
            )
            print(
                f"  L{li:02d} sh_w2 ({cname:6s} {m['sec']:4.1f}s): sqnr={sqnr:5.2f}dB | "
                f"H-ret s1={m['ret_s1_h']:6.2f}% s2={m['ret_s2_h']:6.2f}% | orth={m['orth_noise']:.4f}",
                flush=True,
            )
            del W0, Wt, Wq, H, Hq, Hop, Ball_rot, Q_orig, res, st_om
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 4) Routed experts down_proj (29L x 64 experts, exact Stage-1, in-place byte-range patch!)
        # ------------------------------------------------------------------
        exps = [int(e) for e in info["experts"]]
        if exps:
            t_rt = time.time()
            p = f"layers.{li}.ffn.fitq2"
            n_e = len(exps)
            desc_sel0 = ex0.read_bytes(f"{p}.desc_sel")
            sr_sel0 = np.frombuffer(ex0.read_bytes(f"{p}.dn_s_row_sel"), dtype="<f4").reshape(n_e, 5120)
            os_sel0 = ex0.read_bytes(f"{p}.dn_out_signs_sel")
            si_sel0 = ex0.read_bytes(f"{p}.dn_sign_in_sel")
            si_sel1 = ex1.read_bytes(f"{p}.dn_sign_in_sel")
            ol0 = np.frombuffer(ex0.read_bytes(f"{p}.dn_offs_lens"), dtype="<i8").reshape(n_e, 2)
            ol1 = np.frombuffer(ex1.read_bytes(f"{p}.dn_offs_lens"), dtype="<i8").reshape(n_e, 2)
            st_buf0 = ex0.read_bytes(f"{p}.dn_streams_sel")
            st_buf1 = ex1.read_bytes(f"{p}.dn_streams_sel")

            # Compute relative byte offsets inside st_buf0/st_buf1
            rel_starts = np.zeros(n_e, dtype=np.int64)
            if n_e > 1:
                rel_starts[1:] = np.cumsum(ol0[:-1, 1])

            new_desc = bytearray(n_e * 40)
            new_s_row = np.empty((n_e, 5120), dtype="<f4")
            new_st0 = bytearray(len(st_buf0))
            new_st1 = bytearray(len(st_buf1))
            r1_list = []

            bs = int(args.expert_batch)
            for b0 in range(0, n_e, bs):
                b1 = min(n_e, b0 + bs)
                items: list[Item] = []
                meta_b = []
                for idx_e in range(b0, b1):
                    e_id = exps[idx_e]
                    d_raw = desc_sel0[idx_e * 40 : (idx_e + 1) * 40]
                    gu_o, dn_o, gu_u, dn_u, gc, dc, gi, di = struct.unpack("<QQffffII", d_raw)
                    cname, dw, ctr = MOE_ID_TO_CODE[di]
                    cc = get_code(cname)
                    r_off = int(rel_starts[idx_e])
                    seg_len = int(ol0[idx_e, 1])
                    w0_arr = np.frombuffer(st_buf0[r_off : r_off + seg_len], dtype="<u4").reshape(320, 72, dw)
                    w1_arr = np.frombuffer(st_buf1[r_off : r_off + seg_len], dtype="<u4").reshape(320, 72, dw)
                    w_full = np.ascontiguousarray(np.concatenate([w0_arr, w1_arr], axis=1))  # [320, 144, dw]

                    if getattr(cc.pm, "is_split", False):
                        st_in = split_streams_to_states(w_full.reshape(-1), cc, 5120, 2304, f"L{li}.e{e_id}", device=device)
                    else:
                        st_in = streams_to_states(w_full.reshape(-1), cc.L, cc.kS, cc.V, 5120, 2304, device=device)
                    q_grid = untile(cc.pm.qbytes(st_in))  # [5120, 2304] uint8 on GPU
                    s_in_t = torch.from_numpy(sr_sel0[idx_e].copy()).to(device=device, dtype=torch.float32)
                    Wr0 = dequant_packed(q_grid, dc, dn_u, s_in_t)

                    si0_e = si_sel0[idx_e * 144 : (idx_e + 1) * 144]
                    si1_e = si_sel1[idx_e * 144 : (idx_e + 1) * 144]
                    os_e = os_sel0[idx_e * 640 : (idx_e + 1) * 640]
                    neg_in = unpack_signs(np.frombuffer(si0_e + si1_e, dtype=np.uint8), 2304, "dn.in")
                    neg_out = unpack_signs(np.frombuffer(os_e, dtype=np.uint8), 5120, "dn.out")
                    U = rht_from_signs(2304, 128, neg_in, device)
                    V = rht_from_signs(5120, 128, neg_out, device)

                    W0 = unrotate_weight(Wr0, U, V)
                    Wt, d1n = make_stage1_target(W0, B, s_rt)
                    Wq = rotate_weight(Wt, U, V).contiguous()
                    B_rot = orthonormalize_rows(rotate_basis_rows(B, V))
                    Hop = (I_5120 + float(args.beta) * (B_rot.double().T @ B_rot.double())).contiguous()

                    qtz = cc.quantizer(f"L{li}.e{e_id}", fp32_scales=True, srow_refit=True)
                    nm = f"e{idx_e}"
                    items.append(Item(name=nm, W=Wq, H=I_2304, q=qtz, Hop=Hop, consume_w=True))
                    meta_b.append((idx_e, e_id, cname, dw, gu_o, dn_o, gu_u, gc, dc, gi, di, U, V, Wt, d1n, r_off, seg_len))
                    del st_in, q_grid, Wr0, W0, B_rot

                res_b = round_items(items, damp=0.01, lazy=128)
                for (idx_e, e_id, cname, dw, gu_o, dn_o, gu_u, gc, dc, gi, di, U, V, Wt, d1n, r_off, seg_len) in meta_b:
                    r_res = res_b[f"e{idx_e}"]
                    cc = get_code(cname)
                    # Verify Stage-1 Frobenius retention
                    Q_orig = unrotate_weight(r_res.Q, U, V)
                    p1 = float(torch.linalg.norm(B.double() @ (Q_orig - Wt).double()).item())
                    r1_list.append(100.0 * (1.0 - p1 / max(d1n, 1e-12)))

                    st_om = pack_states_om(f"L{li}.e{e_id}", cname, r_res.states, 5120, 2304)  # [320, 144, dw]
                    b_r0 = np.ascontiguousarray(st_om[:, :72, :]).tobytes()
                    b_r1 = np.ascontiguousarray(st_om[:, 72:, :]).tobytes()
                    if len(b_r0) != seg_len or len(b_r1) != seg_len:
                        raise ValueError(f"L{li}.e{e_id}: packed len {len(b_r0)} != {seg_len}")
                    new_st0[r_off : r_off + seg_len] = b_r0
                    new_st1[r_off : r_off + seg_len] = b_r1
                    new_s_row[idx_e, :] = r_res.s.float().reshape(5120).cpu().numpy()
                    new_desc[idx_e * 40 : (idx_e + 1) * 40] = struct.pack(
                        "<QQffffII", gu_o, dn_o, gu_u, float(cc.unit), gc, dc, gi, di
                    )
                del items, res_b, meta_b
                torch.cuda.empty_cache()

            ids_bytes = np.asarray(exps, dtype="<i4").tobytes()
            for r, wr, ol_r, st_r in [(0, wr0, ol0, new_st0), (1, wr1, ol1, new_st1)]:
                wr.add(f"{p}.desc|None|patch_ids", "int32", [n_e], ids_bytes)
                wr.add(f"{p}.desc|None|patch_data", "uint8", [n_e, 40], new_desc)
                wr.add(f"{p}.down_s_row|None|patch_ids", "int32", [n_e], ids_bytes)
                wr.add(f"{p}.down_s_row|None|patch_data", "uint8", [n_e, 5120 * 4], new_s_row.tobytes())
                wr.add(f"{p}.down_streams|None|patch_offs", "int64", [n_e], np.ascontiguousarray(ol_r[:, 0], dtype="<i8").tobytes())
                wr.add(f"{p}.down_streams|None|patch_lens", "int64", [n_e], np.ascontiguousarray(ol_r[:, 1], dtype="<i8").tobytes())
                wr.add(f"{p}.down_streams|None|patch_data", "uint8", [len(st_r)], st_r)

            dt_rt = time.time() - t_rt
            mean_r1, min_r1 = float(np.mean(r1_list)), float(np.min(r1_list))
            stats["routed"].append({"layer": li, "n_experts": n_e, "ret_s1_f_mean": mean_r1, "ret_s1_f_min": min_r1, "sec": dt_rt})
            print(
                f"  L{li:02d} routed ({n_e:2d} exp, {dt_rt:5.1f}s = {dt_rt/n_e:.2f}s/exp): "
                f"F-ret s1 mean={mean_r1:6.2f}% min={min_r1:6.2f}%",
                flush=True,
            )

    sz0 = wr0.close()
    sz1 = wr1.close()
    ex0.close()
    ex1.close()

    if args.stats_json:
        with open(args.stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

    dt_all = time.time() - t_all
    print(
        f"\n[DONE in {dt_all/60:.1f} min] rank0={sz0/(1<<30):.2f} GiB ({len(wr0.index)} keys), "
        f"rank1={sz1/(1<<30):.2f} GiB ({len(wr1.index)} keys)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ex = sub.add_parser("extract")
    p_ex.add_argument("--rank", type=int, required=True)
    p_ex.add_argument("--rank-cache", required=True)
    p_ex.add_argument("--plan", required=True)
    p_ex.add_argument("--out", required=True)

    p_bd = sub.add_parser("build")
    p_bd.add_argument("--fitq2-dir", default="/home/ubuntu/ai/llm/fitq2")
    p_bd.add_argument("--fitq15-work", default="/home/ubuntu/ai/llm/fitq15_work")
    p_bd.add_argument("--overlay", default="/home/ubuntu/ai/llm/fitq15_work/deepseek_v41_1214_unbound_v2.safetensors")
    p_bd.add_argument("--plan", required=True)
    p_bd.add_argument("--extract-r0", required=True)
    p_bd.add_argument("--extract-r1", required=True)
    p_bd.add_argument("--out-r0", required=True)
    p_bd.add_argument("--out-r1", required=True)
    p_bd.add_argument("--stats-json", default="")
    p_bd.add_argument("--beta", type=float, default=2000.0)
    p_bd.add_argument("--expert-batch", type=int, default=16)
    p_bd.add_argument("--only-layer", type=int, default=-1)

    args = ap.parse_args()
    if args.cmd == "extract":
        cmd_extract(args)
    else:
        cmd_build(args)


if __name__ == "__main__":
    main()
