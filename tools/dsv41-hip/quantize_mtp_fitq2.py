#!/usr/bin/env python3
"""Quantize DeepSeek-V4.1-Flash DSpark MTP routed experts (`mtp.{0,1,2}.ffn.experts.{0..127}`)
and/or DSpark MTP FP8 linears (`mtp.{0,1,2}.{attn.*,ffn.shared_experts.*}` + `mtp.0.main_proj`)
from lossless BF16 safetensors shards into Pure FITQ 2.0 Block-128 TP=2 sidecars (TFDSRK01)
for StrixFold (`TF_DS_WEIGHT_OVERRIDE`), and optionally repack them into main TP=2 rank caches.

Why:
  - Legacy DSpark MTP routed experts use Q4_0 (4.50 bpw = 3.56 GiB/node).
    Converting to FITQ 2.0 `fq2p5` (2.50 bpw -> 1.99 GiB/node) saves +1.57 GiB/node VRAM,
    and `fq2` (2.00 bpw -> 1.59 GiB/node) saves +1.97 GiB/node VRAM — with 0.00% effect on
    main-model logits/outputs (target model verifies every draft token) and faster drafter pass_ms!
  - Legacy DSpark MTP dense linears use FP8 (329.87 MiB/rank across 37 tensors).
    Converting to FITQ 2.0 `fq4` (4.00 bpw -> ~166 MiB/rank) saves another ~164 MiB/node VRAM
    (or `fq3p5` -> ~145 MiB/rank, saving ~185 MiB/node) AND unlocks every fused FITQ 2.0 drafter
    path (`hc_finish_dec_rot_q1`, `pairSmallBf16`, `rmsnormRot256`+RoPE, `woaFromAttnParts`/`woaInvRope`,
    `sharedSwigluFused`/`sharedSwigluPreFused`).

Usage:
  # 1. Self-test TP=2 sharding, sign-bit packing, operator parity, and repack replacement:
  python quantize_mtp_fitq2.py --self-test

  # 2. Build TP=2 routed-expert sidecars (`fq2p5` or `fq2`) from MTP shards (model-00056..00062):
  python quantize_mtp_fitq2.py build \
      --in-dir /home/ubuntu/ai/llm/fitq2_mtp_work/hf \
      --gu-code fq2p5 --dn-code fq2p5 \
      --out-r0 /home/ubuntu/ai/llm/fitq2_mtp_work/out/rank0of2-mtp-fq2p5.bin \
      --out-r1 /home/ubuntu/ai/llm/fitq2_mtp_work/out/rank1of2-mtp-fq2p5.bin

  # 3. Build TP=2 MTP linear sidecars (`fq4` default, or `fq3p5`) from shards 00056/58/60/62:
  python quantize_mtp_fitq2.py build-linears \
      --in-dir /home/ubuntu/ai/llm/fitq2_mtp_work/hf \
      --code fq4 \
      --out-r0 /home/ubuntu/ai/llm/fitq2_mtp_work/out/rank0of2-mtp-linears-fq4.bin \
      --out-r1 /home/ubuntu/ai/llm/fitq2_mtp_work/out/rank1of2-mtp-linears-fq4.bin

  # 4. Repack an existing main TFDSRK01 rank cache (pure stdlib Python, runnable on cluster nodes):
  python3 quantize_mtp_fitq2.py repack \
      --base-cache ~/models/tf-port/fitq2-325/rank0/rank-cache/rank0of2-fitq2-325.bin \
      --mtp-sidecar ~/models/tf-port/fitq2-325/sidecars/rank0of2-mtp-linears-fq4.bin \
      --out ~/models/tf-port/fitq2-325/rank0/rank-cache/rank0of2-fitq2-325.new.bin
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

# Canonical FITQ 2.0 MoE code table matching fitq2_moe.hip & build_fitq2_cache.py
MOE_CODE_MAP: dict[str, tuple[int, int, float]] = {
    "fq0p75": (1,  6,  1.0),
    "fq1":    (2,  8,  7.5),
    "fq1p25": (3,  10, 15.0),
    "fq1p5":  (4,  12, 15.0),
    "fq1p75": (5,  14, 15.0),
    "fq2":    (6,  16, 22.5),
    "fq2p5":  (7,  20, 22.5),
    "fq3":    (8,  24, 19.0),
    "fq3p5":  (9,  28, 21.0),
    "fq4":    (10, 32, 28.5),
}

# Canonical FITQ 2.0 Block-128 linear code table matching fitq2_linear.hip, weights.zig, & build_fitq2_cache.py
LINEAR_CODE_MAP: dict[str, tuple[int, int, float]] = {
    "fq3p5": (2, 28, 21.0),
    "fq4":   (3, 32, 28.5),
    "fq5":   (4, 40, 114.5 - 128.0),
    "fq6":   (5, 48, 120.0 - 128.0),
    "fq5p5": (6, 44, 97.5 - 128.0),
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
            raise ValueError(f"{path}: bad TFDSRK01 magic {magic!r}")
        self.f.seek(at)
        self.entries: list[list] = json.loads(self.f.read(sz - 16 - at))
        self.by_key = {r[0]: r for r in self.entries}

    def close(self) -> None:
        self.f.close()


class TfdsrkWriter:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "wb", buffering=16 * 1024 * 1024)
        self.offset = 0
        self.index: list[list] = []

    def _expect(self, key: str, dtype: str, shape: list[int], nbytes: int) -> None:
        want = DTYPE_BYTES[dtype]
        for d in shape:
            want *= int(d)
        if nbytes != want:
            raise ValueError(f"{key}: expected {want} bytes for {dtype}{shape}, got {nbytes}")

    def add(self, key: str, dtype: str, shape: list[int], data: bytes | bytearray | memoryview) -> None:
        self._expect(key, dtype, shape, len(data))
        self.f.write(data)
        self.index.append([key, dtype, [int(d) for d in shape], self.offset, len(data)])
        self.offset += len(data)

    def copy_from(self, rd: TfdsrkReader, key: str) -> None:
        _, dtype, shape, off, nbytes = rd.by_key[key]
        self._expect(key, dtype, shape, nbytes)
        rd.f.seek(off)
        rem = nbytes
        start = self.offset
        while rem > 0:
            buf = rd.f.read(min(rem, 32 * 1024 * 1024))
            if not buf:
                raise EOFError(f"{rd.path}: short read copying {key}")
            self.f.write(buf)
            rem -= len(buf)
        self.offset += nbytes
        self.index.append([key, dtype, [int(d) for d in shape], start, nbytes])

    def add_fitq_linear(
        self,
        prefix: str,
        cols: tuple[int, int] | None,
        rows: tuple[int, int] | None,
        *,
        kind: int,
        n: int,
        k: int,
        rot_in: int,
        rot_out: int,
        unit: float,
        c_shift: float,
        streams_om,  # uint32 [N/16, K/16, W] output_major
        s_row,       # float32 [N]
        sign_in,     # uint32 [K/32]
        out_signs,   # uint32 [N/32] or None
    ) -> None:
        cs = f"({cols[0]}, {cols[1]})" if cols is not None else "None"
        rs = f"({rows[0]}, {rows[1]})" if rows is not None else "None"
        base = f"{prefix}|{cs}|{rs}|"
        meta_i32 = struct.pack("<5i", kind, n, k, rot_in, rot_out)
        meta_f32 = struct.pack("<2f", float(unit), float(c_shift))
        st_bytes = streams_om.astype("<u4", copy=False).tobytes()
        sr_bytes = s_row.astype("<f4", copy=False).tobytes()
        si_bytes = sign_in.astype("<u4", copy=False).tobytes()

        self.add(base + "fitq_meta_i32", "int32", [5], meta_i32)
        self.add(base + "fitq_meta_f32", "float32", [2], meta_f32)
        self.add(base + "fitq_streams", "uint8", [len(st_bytes)], st_bytes)
        self.add(base + "fitq_s_row", "float32", [n], sr_bytes)
        if out_signs is not None:
            os_bytes = out_signs.astype("<u4", copy=False).tobytes()
            self.add(base + "fitq_out_signs", "uint8", [len(os_bytes)], os_bytes)
        self.add(base + "fitq_sign_in", "uint8", [len(si_bytes)], si_bytes)

    def close(self) -> tuple[int, int]:
        idx_off = self.offset
        jb = json.dumps(self.index, separators=(",", ":")).encode("ascii")
        self.f.write(jb)
        self.f.write(struct.pack("<Q8s", idx_off, b"TFDSRK01"))
        self.f.flush()
        total = self.f.tell()
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.fdatasync(self.f.fileno())
                os.posix_fadvise(self.f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        self.f.close()
        return len(self.index), total


def _import_fitq2(fitq2_dir: str):
    if fitq2_dir not in sys.path:
        sys.path.insert(0, fitq2_dir)
    import numpy as np
    import torch
    from fitq.format.codes import CodeChoice
    from fitq.format.hadamard import RHT, name_seed, rotate_weight, unrotate_weight
    from fitq.format.header import (
        check_and_pack_split_streams,
        check_and_pack_streams,
        dequant_packed,
        pack_signs,
        rht_from_signs,
        split_streams_to_states,
        streams_to_states,
        unpack_signs,
        untile,
    )
    return {
        "np": np, "torch": torch, "CodeChoice": CodeChoice,
        "RHT": RHT, "name_seed": name_seed,
        "rotate_weight": rotate_weight, "unrotate_weight": unrotate_weight,
        "check_and_pack_split_streams": check_and_pack_split_streams,
        "check_and_pack_streams": check_and_pack_streams,
        "dequant_packed": dequant_packed, "pack_signs": pack_signs,
        "rht_from_signs": rht_from_signs,
        "split_streams_to_states": split_streams_to_states,
        "streams_to_states": streams_to_states,
        "unpack_signs": unpack_signs, "untile": untile,
    }


def _pack_states_om(fq, name: str, cc, states, n: int, k: int):
    np = fq["np"]
    if getattr(cc.pm, "is_split", False):
        words = fq["check_and_pack_split_streams"](name, states, cc, n, k)
    else:
        words = fq["check_and_pack_streams"](name, states, cc.L, cc.kS, cc.V, n, k)
    return np.ascontiguousarray(words, dtype="<u4").reshape(n // 16, k // 16, words.shape[-1])


def _quantize_matrix_id(fq, name: str, cc, W_rot, I_k):
    """Exact H=I FITQ 2.0 Block-128 quantization (0-bit identical to round_items with H=I, Hop=None)."""
    q = cc.quantizer(name, fp32_scales=True, srow_refit=True)
    q.fit(W_rot, I_k)
    q.fit_group(W_rot, 0)
    Q = q.quantize(W_rot, 0)
    Q, s = q.refit_row_scales(W_rot, I_k, Q, q.s)
    n, k = int(W_rot.shape[0]), int(W_rot.shape[1])
    states = q.last_states.reshape(n // 16, k // 16, -1)
    st_om = _pack_states_om(fq, name, cc, states, n, k)
    s_np = s.float().reshape(n).cpu().numpy()
    err = float(fq["torch"].linalg.norm((Q - W_rot).double()).item())
    ref = float(fq["torch"].linalg.norm(W_rot.double()).item())
    sqnr_db = -20.0 * math.log10(max(err / max(ref, 1e-12), 1e-12))
    return Q, s_np, st_om, sqnr_db


def cmd_self_test(args: argparse.Namespace) -> None:
    """Verify exact TP=2 sharding, sign packing, and SwiGLU FFN parity against full unsharded expert."""
    fq = _import_fitq2(args.fitq2_dir)
    np, torch = fq["np"], fq["torch"]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d, inter_full = 5120, 2304
    inter = inter_full // 2  # 1152
    ht_i, ht_full, nt_d = inter // 16, inter_full // 16, d // 16
    w_half, w_full = inter // 32, inter_full // 32

    torch.manual_seed(1234)
    w1 = torch.randn(inter_full, d, device=dev, dtype=torch.bfloat16).float() * 0.02
    w3 = torch.randn(inter_full, d, device=dev, dtype=torch.bfloat16).float() * 0.02
    w2 = torch.randn(d, inter_full, device=dev, dtype=torch.bfloat16).float() * 0.02
    W_gu = torch.cat([w1, w3], dim=0).contiguous()
    I_d = torch.eye(d, device=dev, dtype=torch.float32)
    I_i = torch.eye(inter_full, device=dev, dtype=torch.float32)

    for cname in ("fq2p5", "fq2"):
        cc = fq["CodeChoice"](cname, "1x")
        cid, w_tile, ctr = MOE_CODE_MAP[cname]
        assert abs(ctr - float(cc.centre)) < 1e-6

        U_gu = fq["RHT"](d, fq["name_seed"]("test.gu.in", 0), max_block=128, device=dev)
        V_gu = fq["RHT"](2 * inter_full, fq["name_seed"]("test.gu.out", 0), max_block=128, device=dev)
        U_dn = fq["RHT"](inter_full, fq["name_seed"]("test.dn.in", 0), max_block=128, device=dev)
        V_dn = fq["RHT"](d, fq["name_seed"]("test.dn.out", 0), max_block=128, device=dev)

        Q_gu_rot, s_gu, st_gu_om, sq_gu = _quantize_matrix_id(fq, "st.gu", cc, fq["rotate_weight"](W_gu, U_gu, V_gu).contiguous(), I_d)
        Q_dn_rot, s_dn, st_dn_om, sq_dn = _quantize_matrix_id(fq, "st.dn", cc, fq["rotate_weight"](w2, U_dn, V_dn).contiguous(), I_i)

        # Full reference operator
        Q_gu_full = fq["unrotate_weight"](Q_gu_rot, U_gu, V_gu)
        Q_dn_full = fq["unrotate_weight"](Q_dn_rot, U_dn, V_dn)
        x = torch.randn(4, d, device=dev, dtype=torch.float32)
        gu_full = x @ Q_gu_full.T
        mid_full = torch.nn.functional.silu(gu_full[:, :inter_full]) * gu_full[:, inter_full:]
        y_full = mid_full @ Q_dn_full.T

        # Simulate TP=2 rank 0 and rank 1 independent decode + all-reduce
        gu_si_b = bytes(fq["pack_signs"](U_gu.signs < 0))
        gos_u32 = np.frombuffer(fq["pack_signs"](V_gu.signs < 0), dtype="<u4")
        dsi_u32 = np.frombuffer(fq["pack_signs"](U_dn.signs < 0), dtype="<u4")
        dos_b = bytes(fq["pack_signs"](V_dn.signs < 0))

        y_sum = torch.zeros_like(y_full)
        for r in (0, 1):
            # Rank r gate_up streams, s_row, out_signs
            g_st = st_gu_om[r * ht_i : (r + 1) * ht_i, :, :]
            u_st = st_gu_om[ht_full + r * ht_i : ht_full + (r + 1) * ht_i, :, :]
            gu_st_r = np.ascontiguousarray(np.concatenate([g_st, u_st], axis=0))
            gu_sr_r = np.concatenate([s_gu[r * inter : (r + 1) * inter], s_gu[inter_full + r * inter : inter_full + (r + 1) * inter]])
            gu_os_r = np.concatenate([gos_u32[r * w_half : (r + 1) * w_half], gos_u32[w_full + r * w_half : w_full + (r + 1) * w_half]]).tobytes()

            st_in = fq["streams_to_states"](gu_st_r.reshape(-1), cc.L, cc.kS, cc.V, 2 * inter, d, device=dev)
            Wr_gu = fq["dequant_packed"](fq["untile"](cc.pm.qbytes(st_in)), ctr, float(cc.unit), torch.from_numpy(gu_sr_r).to(dev))
            Ur_gu = fq["rht_from_signs"](d, 128, fq["unpack_signs"](np.frombuffer(gu_si_b, dtype=np.uint8), d, "gu.in"), dev)
            Vr_gu = fq["rht_from_signs"](2 * inter, 128, fq["unpack_signs"](np.frombuffer(gu_os_r, dtype=np.uint8), 2 * inter, "gu.out"), dev)
            W_gu_r = fq["unrotate_weight"](Wr_gu, Ur_gu, Vr_gu)

            gu_r = x @ W_gu_r.T
            mid_r = torch.nn.functional.silu(gu_r[:, :inter]) * gu_r[:, inter:]

            # Rank r down streams, s_row, sign_in, out_signs
            dn_st_r = np.ascontiguousarray(st_dn_om[:, r * ht_i : (r + 1) * ht_i, :])
            dn_si_r = dsi_u32[r * w_half : (r + 1) * w_half].tobytes()
            st_dn = fq["streams_to_states"](dn_st_r.reshape(-1), cc.L, cc.kS, cc.V, d, inter, device=dev)
            Wr_dn = fq["dequant_packed"](fq["untile"](cc.pm.qbytes(st_dn)), ctr, float(cc.unit), torch.from_numpy(s_dn.copy()).to(dev))
            Ur_dn = fq["rht_from_signs"](inter, 128, fq["unpack_signs"](np.frombuffer(dn_si_r, dtype=np.uint8), inter, "dn.in"), dev)
            Vr_dn = fq["rht_from_signs"](d, 128, fq["unpack_signs"](np.frombuffer(dos_b, dtype=np.uint8), d, "dn.out"), dev)
            W_dn_r = fq["unrotate_weight"](Wr_dn, Ur_dn, Vr_dn)
            y_sum += mid_r @ W_dn_r.T

        rel = float(torch.linalg.norm(y_sum - y_full) / torch.linalg.norm(y_full))
        assert rel < 1e-5, f"{cname}: TP=2 parity failed: rel={rel}"
        print(f"[self-test] moe {cname:5s}: PASS | gu_sqnr={sq_gu:.2f}dB dn_sqnr={sq_dn:.2f}dB | TP=2 rel_err={rel:.2e}")

    # Verify FITQ 2.0 Block-128 linear TP=2 sharding parity (replicated, split_n, split_k, wo_a_8groups)
    for cname in ("fq4", "fq3p5"):
        cc = fq["CodeChoice"](cname, "1x")
        cid, w_tile, c_shift = LINEAR_CODE_MAP[cname]
        ctr = float(cc.centre)
        for mode, n_full, k_full in (("split_n", 512, 256), ("split_k", 256, 512), ("wo_a_8groups", 1024, 256)):
            W = torch.randn(n_full, k_full, device=dev, dtype=torch.bfloat16).float() * 0.02
            U = fq["RHT"](k_full, fq["name_seed"](f"st.{mode}.in", 0), max_block=128, device=dev)
            V = fq["RHT"](n_full, fq["name_seed"](f"st.{mode}.out", 0), max_block=128, device=dev)
            I_cur = torch.eye(k_full, device=dev, dtype=torch.float32)
            Q_rot, s_row, st_om, sq_db = _quantize_matrix_id(fq, f"st.{mode}", cc, fq["rotate_weight"](W, U, V).contiguous(), I_cur)
            Q_full = fq["unrotate_weight"](Q_rot, U, V)
            si_u32 = np.frombuffer(fq["pack_signs"](U.signs < 0), dtype="<u4")
            os_u32 = np.frombuffer(fq["pack_signs"](V.signs < 0), dtype="<u4")
            x = torch.randn(4, k_full, device=dev, dtype=torch.float32)
            y_ref = x @ Q_full.T

            def deq_part(st_part, sr_part, si_part, os_part, n_p, k_p):
                st_dec = (
                    fq["split_streams_to_states"](st_part.reshape(-1), cc, n_p, k_p, f"st.{mode}", device=dev)
                    if getattr(cc.pm, "is_split", False)
                    else fq["streams_to_states"](st_part.reshape(-1), cc.L, cc.kS, cc.V, n_p, k_p, device=dev)
                )
                Wr = fq["dequant_packed"](fq["untile"](cc.pm.qbytes(st_dec)), ctr, float(cc.unit), torch.from_numpy(sr_part.copy()).to(dev))
                Ur = fq["rht_from_signs"](k_p, 128, fq["unpack_signs"](np.frombuffer(si_part.tobytes(), dtype=np.uint8), k_p, "in"), dev)
                Vr = fq["rht_from_signs"](n_p, 128, fq["unpack_signs"](np.frombuffer(os_part.tobytes(), dtype=np.uint8), n_p, "out"), dev)
                return fq["unrotate_weight"](Wr, Ur, Vr)

            if mode == "split_n":
                hn, ht = n_full // 2, (n_full // 2) // 16
                ys = []
                for r in (0, 1):
                    W_r = deq_part(np.ascontiguousarray(st_om[r * ht : (r + 1) * ht]), s_row[r * hn : (r + 1) * hn], si_u32, os_u32[r * (hn // 32) : (r + 1) * (hn // 32)], hn, k_full)
                    ys.append(x @ W_r.T)
                y_got = torch.cat(ys, dim=1)
            elif mode == "split_k":
                hk, ht = k_full // 2, (k_full // 2) // 16
                y_got = torch.zeros_like(y_ref)
                for r in (0, 1):
                    W_r = deq_part(np.ascontiguousarray(st_om[:, r * ht : (r + 1) * ht]), s_row, si_u32[r * (hk // 32) : (r + 1) * (hk // 32)], os_u32, n_full, hk)
                    y_got += x[:, r * hk : (r + 1) * hk] @ W_r.T
            else:
                ng, gt = n_full // 8, (n_full // 8) // 16
                ys = []
                for g in range(8):
                    W_g = deq_part(np.ascontiguousarray(st_om[g * gt : (g + 1) * gt]), s_row[g * ng : (g + 1) * ng], si_u32, os_u32[g * (ng // 32) : (g + 1) * (ng // 32)], ng, k_full)
                    ys.append(x @ W_g.T)
                y_got = torch.cat(ys, dim=1)
            rel_l = float(torch.linalg.norm(y_got - y_ref) / torch.linalg.norm(y_ref))
            assert rel_l < 1e-5, f"{cname} {mode}: TP=2 parity failed: rel={rel_l}"
        print(f"[self-test] lin {cname:5s}: PASS | split_n / split_k / wo_a_8groups TP=2 rel_err < 1e-5")

    _self_test_repack()


def _self_test_repack() -> None:
    """Pure-stdlib verification that cmd_repack drops replaced FP8/Q4 keys and keeps unrelated keys."""
    with tempfile.TemporaryDirectory() as td:
        p_base = Path(td) / "base.bin"
        p_sc = Path(td) / "sc.bin"
        p_out = Path(td) / "out.bin"
        w = TfdsrkWriter(p_base)
        w.add("layers.0.norm.weight|None", "bfloat16", [4], b"\x00" * 8)
        w.add("mtp.0.attn.wq_a|None|None|fp8_data", "float8_e4m3fn", [4], b"\x01" * 4)
        w.add("mtp.0.attn.wq_a|None|None|fp8_scales", "uint8", [4], b"\x02" * 4)
        w.add("mtp.0.main_proj|None|None|fp8_data", "float8_e4m3fn", [4], b"\x03" * 4)
        w.add("mtp.0.main_proj|None|None|fp8_scales", "uint8", [4], b"\x04" * 4)
        w.add("mtp.0.ffn.q4.w1|None", "uint8", [4], b"\x05" * 4)
        w.close()

        s = TfdsrkWriter(p_sc)
        s.add("mtp.0.attn.wq_a|None|None|fitq_meta_i32", "int32", [5], struct.pack("<5i", 3, 1280, 5120, 128, 128))
        s.add("mtp.0.attn.wq_a|None|None|fitq_meta_f32", "float32", [2], struct.pack("<2f", 1.0, 28.5))
        s.add("mtp.0.main_proj|None|None|fitq_meta_i32", "int32", [5], struct.pack("<5i", 3, 5120, 15360, 128, 128))
        s.close()

        cmd_repack(argparse.Namespace(base_cache=str(p_base), mtp_sidecar=[str(p_sc)], out=str(p_out)))
        rd = TfdsrkReader(p_out)
        keys = set(rd.by_key.keys())
        rd.close()
        assert "layers.0.norm.weight|None" in keys
        assert "mtp.0.attn.wq_a|None|None|fitq_meta_i32" in keys
        assert "mtp.0.main_proj|None|None|fitq_meta_i32" in keys
        assert "mtp.0.attn.wq_a|None|None|fp8_data" not in keys
        assert "mtp.0.attn.wq_a|None|None|fp8_scales" not in keys
        assert "mtp.0.main_proj|None|None|fp8_data" not in keys
        assert "mtp.0.main_proj|None|None|fp8_scales" not in keys
        assert "mtp.0.ffn.q4.w1|None" in keys  # only dropped when sidecar provides .ffn.fitq2.
        print("[self-test] repack    : PASS | dropped replaced FP8 keys and preserved untouched entries")


def cmd_build(args: argparse.Namespace) -> None:
    """Quantize mtp.{0,1,2}.ffn.experts.{0..127} from BF16 safetensors into TP=2 FITQ 2.0 sidecars."""
    fq = _import_fitq2(args.fitq2_dir)
    np, torch = fq["np"], fq["torch"]
    from safetensors import safe_open

    in_dir = Path(args.in_dir)
    with open(in_dir / "fitq_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    shards_meta = manifest["meta"]["shards"]
    tensors_meta = manifest["tensors"]

    if args.gu_code not in MOE_CODE_MAP or args.dn_code not in MOE_CODE_MAP:
        raise ValueError(f"Unsupported codes gu={args.gu_code}, dn={args.dn_code}")
    gc_id, gw, gc_ctr = MOE_CODE_MAP[args.gu_code]
    dc_id, dw, dc_ctr = MOE_CODE_MAP[args.dn_code]
    gu_cc = fq["CodeChoice"](args.gu_code, "1x")
    dn_cc = fq["CodeChoice"](args.dn_code, "1x")
    assert abs(gc_ctr - float(gu_cc.centre)) < 1e-6
    assert abs(dc_ctr - float(dn_cc.centre)) < 1e-6
    gu_unit, dn_unit = float(gu_cc.unit), float(dn_cc.unit)

    d = 5120
    inter_full = 2304
    inter = inter_full // 2  # 1152
    n_experts = 128
    n_mtp = 3
    ht_i, ht_full, nt_d = inter // 16, inter_full // 16, d // 16
    w_half, w_full = inter // 32, inter_full // 32

    device = torch.device("cuda:0")
    I_d = torch.eye(d, device=device, dtype=torch.float32)
    I_i = torch.eye(inter_full, device=device, dtype=torch.float32)

    open_shards: dict[int, object] = {}

    def load_bf16(tname: str) -> torch.Tensor:
        rec = tensors_meta[tname]
        sidx = int(rec["shard"])
        sf = open_shards.get(sidx)
        if sf is None:
            spath = in_dir / shards_meta[sidx]["file"]
            if not spath.exists():
                raise FileNotFoundError(f"Missing shard: {spath}")
            sf = safe_open(str(spath), framework="pt", device="cpu")
            open_shards[sidx] = sf
        return sf.get_tensor(rec["parts"]["data"]).to(device=device, dtype=torch.float32)

    wr0 = TfdsrkWriter(Path(args.out_r0))
    wr1 = TfdsrkWriter(Path(args.out_r1))
    writers = {0: wr0, 1: wr1}
    t_all = time.time()
    stats: dict[str, dict] = {}

    print(
        f"[quantize_mtp_fitq2] gu={args.gu_code} (W={gw}) dn={args.dn_code} (W={dw}) | "
        f"{n_mtp} layers x {n_experts} experts -> TP=2 inter={inter}",
        flush=True,
    )

    for j in range(n_mtp):
        t_lay = time.time()
        p = f"mtp.{j}"
        U_gu = fq["RHT"](d, fq["name_seed"](f"{p}.ffn.experts.gate_up.in", args.seed), max_block=128, device=device)
        gu_si_bytes = bytes(fq["pack_signs"](U_gu.signs < 0))

        desc_bytes = {r: bytearray(n_experts * 40) for r in writers}
        gu_s_row = {r: np.empty((n_experts, 2 * inter), dtype="<f4") for r in writers}
        gu_out_signs = {r: np.empty((n_experts, (2 * inter) // 32), dtype="<u4") for r in writers}
        dn_sign_in = {r: np.empty((n_experts, inter // 32), dtype="<u4") for r in writers}
        dn_s_row = {r: np.empty((n_experts, d), dtype="<f4") for r in writers}
        dn_out_signs = {r: np.empty((n_experts, d // 32), dtype="<u4") for r in writers}

        gu_expert_bytes = (2 * ht_i) * nt_d * gw * 4
        dn_expert_bytes = nt_d * ht_i * dw * 4
        gu_streams_buf = {r: bytearray(n_experts * gu_expert_bytes) for r in writers}
        dn_streams_buf = {r: bytearray(n_experts * dn_expert_bytes) for r in writers}

        gu_word_off = 0
        dn_word_off = 0
        gu_sqnrs, dn_sqnrs = [], []

        for e in range(n_experts):
            w1 = load_bf16(f"{p}.ffn.experts.{e}.w1.weight")
            w3 = load_bf16(f"{p}.ffn.experts.{e}.w3.weight")
            w2 = load_bf16(f"{p}.ffn.experts.{e}.w2.weight")
            W_gu = torch.cat([w1, w3], dim=0).contiguous()
            del w1, w3

            V_gu = fq["RHT"](2 * inter_full, fq["name_seed"](f"{p}.ffn.experts.{e}.gate_up.out", args.seed), max_block=128, device=device)
            Wq_gu = fq["rotate_weight"](W_gu, U_gu, V_gu).contiguous()
            _, s_gu, st_gu_om, sq_gu = _quantize_matrix_id(fq, f"{p}.e{e}.gu", gu_cc, Wq_gu, I_d)
            gu_sqnrs.append(sq_gu)
            del W_gu, Wq_gu

            U_dn = fq["RHT"](inter_full, fq["name_seed"](f"{p}.ffn.experts.{e}.down.in", args.seed), max_block=128, device=device)
            V_dn = fq["RHT"](d, fq["name_seed"](f"{p}.ffn.experts.{e}.down.out", args.seed), max_block=128, device=device)
            Wq_dn = fq["rotate_weight"](w2, U_dn, V_dn).contiguous()
            _, s_dn, st_dn_om, sq_dn = _quantize_matrix_id(fq, f"{p}.e{e}.dn", dn_cc, Wq_dn, I_i)
            dn_sqnrs.append(sq_dn)
            del w2, Wq_dn

            packed_desc = struct.pack(
                "<QQffffII", gu_word_off, dn_word_off, gu_unit, dn_unit, gc_ctr, dc_ctr, gc_id, dc_id
            )
            gos_u32 = np.frombuffer(fq["pack_signs"](V_gu.signs < 0), dtype="<u4")
            dsi_u32 = np.frombuffer(fq["pack_signs"](U_dn.signs < 0), dtype="<u4")
            dos_u32 = np.frombuffer(fq["pack_signs"](V_dn.signs < 0), dtype="<u4")

            for r in (0, 1):
                desc_bytes[r][e * 40 : (e + 1) * 40] = packed_desc
                gu_s_row[r][e, :inter] = s_gu[r * inter : (r + 1) * inter]
                gu_s_row[r][e, inter:] = s_gu[inter_full + r * inter : inter_full + (r + 1) * inter]
                gu_out_signs[r][e, :w_half] = gos_u32[r * w_half : (r + 1) * w_half]
                gu_out_signs[r][e, w_half:] = gos_u32[w_full + r * w_half : w_full + (r + 1) * w_half]
                dn_sign_in[r][e, :] = dsi_u32[r * w_half : (r + 1) * w_half]
                dn_s_row[r][e, :] = s_dn
                dn_out_signs[r][e, :] = dos_u32

                g_b = np.ascontiguousarray(st_gu_om[r * ht_i : (r + 1) * ht_i, :, :]).tobytes()
                u_b = np.ascontiguousarray(st_gu_om[ht_full + r * ht_i : ht_full + (r + 1) * ht_i, :, :]).tobytes()
                gu_off_b = e * gu_expert_bytes
                gu_streams_buf[r][gu_off_b : gu_off_b + len(g_b)] = g_b
                gu_streams_buf[r][gu_off_b + len(g_b) : gu_off_b + gu_expert_bytes] = u_b

                d_b = np.ascontiguousarray(st_dn_om[:, r * ht_i : (r + 1) * ht_i, :]).tobytes()
                dn_off_b = e * dn_expert_bytes
                dn_streams_buf[r][dn_off_b : dn_off_b + dn_expert_bytes] = d_b

            gu_word_off += (2 * ht_i) * nt_d * gw
            dn_word_off += nt_d * ht_i * dw

            if (e + 1) % 32 == 0 or e == n_experts - 1:
                dt = time.time() - t_lay
                print(
                    f"  {p}: {e+1:3d}/{n_experts} ({dt:5.1f}s, {dt/(e+1):.2f}s/exp) | "
                    f"gu_sqnr={np.mean(gu_sqnrs):.2f}dB dn_sqnr={np.mean(dn_sqnrs):.2f}dB",
                    flush=True,
                )

        meta_i32 = struct.pack("<4i", 0, n_experts, d, inter)
        for r, w in writers.items():
            w.add(f"{p}.ffn.fitq2.meta_i32|None", "int32", [4], meta_i32)
            w.add(f"{p}.ffn.fitq2.desc|None", "uint8", [n_experts * 40], desc_bytes[r])
            w.add(f"{p}.ffn.fitq2.gu_sign_in|None", "uint8", [len(gu_si_bytes)], gu_si_bytes)
            w.add(f"{p}.ffn.fitq2.gu_s_row|None", "float32", [n_experts, 2 * inter], gu_s_row[r].tobytes())
            w.add(f"{p}.ffn.fitq2.gu_out_signs|None", "uint8", [gu_out_signs[r].nbytes], gu_out_signs[r].tobytes())
            w.add(f"{p}.ffn.fitq2.gu_streams|None", "uint8", [len(gu_streams_buf[r])], gu_streams_buf[r])
            w.add(f"{p}.ffn.fitq2.down_sign_in|None", "uint8", [dn_sign_in[r].nbytes], dn_sign_in[r].tobytes())
            w.add(f"{p}.ffn.fitq2.down_s_row|None", "float32", [n_experts, d], dn_s_row[r].tobytes())
            w.add(f"{p}.ffn.fitq2.down_out_signs|None", "uint8", [dn_out_signs[r].nbytes], dn_out_signs[r].tobytes())
            w.add(f"{p}.ffn.fitq2.down_streams|None", "uint8", [len(dn_streams_buf[r])], dn_streams_buf[r])

        stats[p] = {
            "gu_sqnr_mean": float(np.mean(gu_sqnrs)),
            "gu_sqnr_min": float(np.min(gu_sqnrs)),
            "dn_sqnr_mean": float(np.mean(dn_sqnrs)),
            "dn_sqnr_min": float(np.min(dn_sqnrs)),
            "sec": time.time() - t_lay,
        }
        del gu_streams_buf, dn_streams_buf
        torch.cuda.empty_cache()

    n0, sz0 = wr0.close()
    n1, sz1 = wr1.close()
    if args.stats_json:
        with open(args.stats_json, "w", encoding="utf-8") as f:
            json.dump({"gu_code": args.gu_code, "dn_code": args.dn_code, "layers": stats}, f, indent=2)
    print(
        f"\n[DONE in {(time.time()-t_all)/60:.1f} min] "
        f"rank0={sz0/(1<<30):.2f} GiB ({n0} keys), rank1={sz1/(1<<30):.2f} GiB ({n1} keys)",
        flush=True,
    )


def cmd_build_linears(args: argparse.Namespace) -> None:
    """Quantize all 37 DSpark MTP FP8 linears (`mtp.{0,1,2}.{attn.*,ffn.shared_experts.*}` + `mtp.0.main_proj`)
    from lossless BF16 safetensors shards (00056/58/60/62) into Pure FITQ 2.0 Block-128 TP=2 sidecars.

    Shared input sign strategy (unlocks every fused FITQ 2.0 drafter kernel):
      - `mtp.{0,1,2}.attn.{wq_a, wkv}` share `mtp.attn.in` (unlocks `hc_finish_dec_rot_q1`, `pairSmallBf16`,
        and single-rotation `mainKeys` across all 3 stages!)
      - `mtp.{j}.attn.wo_a.slice.{0..7}` share `mtp.{j}.attn.wo_a.in` (unlocks `woaFromAttnParts` & `woaInvRope`)
      - `mtp.{j}.ffn.shared_experts.{w1, w3}` reuse `mtp.{j}.ffn.experts.gate_up.in` (identical seed to `cmd_build`,
        unlocking `sharedSwigluFused` for R<=16 and `sharedSwigluPreFused` for Par4 R=20!)
    """
    fq = _import_fitq2(args.fitq2_dir)
    np, torch = fq["np"], fq["torch"]
    from safetensors import safe_open

    in_dir = Path(args.in_dir)
    with open(in_dir / "fitq_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    shards_meta = manifest["meta"]["shards"]
    tensors_meta = manifest["tensors"]

    main_code = args.main_proj_code or args.code
    for cname in (args.code, main_code):
        if cname not in LINEAR_CODE_MAP:
            raise ValueError(f"Unsupported linear code {cname!r}; choose from {sorted(LINEAR_CODE_MAP)}")

    cc_map = {c: fq["CodeChoice"](c, "1x") for c in {args.code, main_code}}
    device = torch.device("cuda:0")
    eye_cache: dict[int, torch.Tensor] = {}

    def get_eye(k_dim: int) -> torch.Tensor:
        if k_dim not in eye_cache:
            eye_cache[k_dim] = torch.eye(k_dim, device=device, dtype=torch.float32)
        return eye_cache[k_dim]

    open_shards: dict[int, object] = {}

    def load_bf16(tname: str) -> torch.Tensor:
        rec = tensors_meta[tname]
        sidx = int(rec["shard"])
        sf = open_shards.get(sidx)
        if sf is None:
            spath = in_dir / shards_meta[sidx]["file"]
            if not spath.exists():
                raise FileNotFoundError(f"Missing shard: {spath}")
            sf = safe_open(str(spath), framework="pt", device="cpu")
            open_shards[sidx] = sf
        return sf.get_tensor(rec["parts"]["data"]).to(device=device, dtype=torch.float32)

    wr0 = TfdsrkWriter(Path(args.out_r0))
    wr1 = TfdsrkWriter(Path(args.out_r1))
    writers = {0: wr0, 1: wr1}
    t_all = time.time()
    stats: dict[str, dict] = {}

    print(
        f"[quantize_mtp_fitq2 build-linears] code={args.code} main_proj_code={main_code} | 37 MTP linears/rank -> TP=2",
        flush=True,
    )

    def quant_and_write(
        tname: str,
        prefix: str,
        mode: str,
        U_in,
        code_name: str,
        out_seed_name: str,
    ) -> None:
        t0 = time.time()
        cc = cc_map[code_name]
        kind_id, _, c_shift = LINEAR_CODE_MAP[code_name]
        unit = float(cc.unit)
        W = load_bf16(tname)
        N, K = int(W.shape[0]), int(W.shape[1])
        if N % 128 != 0 or K % 128 != 0:
            raise ValueError(f"{tname}: shape [{N}, {K}] not divisible by 128")
        V_out = fq["RHT"](N, fq["name_seed"](out_seed_name, args.seed), max_block=128, device=device)
        W_rot = fq["rotate_weight"](W, U_in, V_out).contiguous()
        del W
        I_k = get_eye(K)
        _, s_row, st_om, sqnr_db = _quantize_matrix_id(fq, prefix, cc, W_rot, I_k)
        del W_rot
        si_u32 = np.frombuffer(fq["pack_signs"](U_in.signs < 0), dtype="<u4")
        os_u32 = np.frombuffer(fq["pack_signs"](V_out.signs < 0), dtype="<u4")

        if mode == "replicated":
            for r, w in writers.items():
                w.add_fitq_linear(
                    prefix, None, None,
                    kind=kind_id, n=N, k=K, rot_in=128, rot_out=128,
                    unit=unit, c_shift=c_shift,
                    streams_om=st_om, s_row=s_row, sign_in=si_u32, out_signs=os_u32,
                )
        elif mode == "split_n":
            hn, ht = N // 2, (N // 2) // 16
            for r, w in writers.items():
                c0, c1 = r * hn, (r + 1) * hn
                w.add_fitq_linear(
                    prefix, (c0, c1), None,
                    kind=kind_id, n=hn, k=K, rot_in=128, rot_out=128,
                    unit=unit, c_shift=c_shift,
                    streams_om=np.ascontiguousarray(st_om[r * ht : (r + 1) * ht, :, :]),
                    s_row=s_row[c0:c1], sign_in=si_u32, out_signs=os_u32[c0 // 32 : c1 // 32],
                )
        elif mode == "split_k":
            hk, ht = K // 2, (K // 2) // 16
            for r, w in writers.items():
                k0, k1 = r * hk, (r + 1) * hk
                w.add_fitq_linear(
                    prefix, None, (k0, k1),
                    kind=kind_id, n=N, k=hk, rot_in=128, rot_out=128,
                    unit=unit, c_shift=c_shift,
                    streams_om=np.ascontiguousarray(st_om[:, r * ht : (r + 1) * ht, :]),
                    s_row=s_row, sign_in=si_u32[k0 // 32 : k1 // 32], out_signs=os_u32,
                )
        elif mode == "wo_a_8groups":
            if N != 8192 or K != 4096:
                raise ValueError(f"{tname}: expected wo_a [8192, 4096], got [{N}, {K}]")
            ng, gt = 1024, 1024 // 16
            for r, w in writers.items():
                for g_loc in range(4):
                    g = r * 4 + g_loc
                    r0, r1 = g * ng, (g + 1) * ng
                    w.add_fitq_linear(
                        f"{prefix}.slice.{g}", None, None,
                        kind=kind_id, n=ng, k=K, rot_in=128, rot_out=128,
                        unit=unit, c_shift=c_shift,
                        streams_om=np.ascontiguousarray(st_om[g * gt : (g + 1) * gt, :, :]),
                        s_row=s_row[r0:r1], sign_in=si_u32, out_signs=os_u32[r0 // 32 : r1 // 32],
                    )
        else:
            raise ValueError(f"Unknown mode {mode!r}")

        dt = time.time() - t0
        stats[prefix] = {"shape": [N, K], "mode": mode, "code": code_name, "sqnr_db": sqnr_db, "sec": dt}
        print(f"  {prefix:34s} [{N:5d} x {K:5d}] {mode:12s} {code_name:5s} sqnr={sqnr_db:5.2f}dB ({dt:4.1f}s)", flush=True)

    try:
        # Shared across all mtp.{0,1,2}.attn.{wq_a, wkv} -> fuses hc_finish_dec_rot_q1 + pairSmallBf16 + single-rot mainKeys!
        U_attn_in = fq["RHT"](5120, fq["name_seed"]("mtp.attn.in", args.seed), max_block=128, device=device)
        for j in range(3):
            p = f"mtp.{j}"
            quant_and_write(f"{p}.attn.wq_a.weight", f"{p}.attn.wq_a", "replicated", U_attn_in, args.code, f"{p}.attn.wq_a.out")
            quant_and_write(f"{p}.attn.wkv.weight", f"{p}.attn.wkv", "replicated", U_attn_in, args.code, f"{p}.attn.wkv.out")

            U_wqb = fq["RHT"](1280, fq["name_seed"](f"{p}.attn.wq_b.in", args.seed), max_block=128, device=device)
            quant_and_write(f"{p}.attn.wq_b.weight", f"{p}.attn.wq_b", "split_n", U_wqb, args.code, f"{p}.attn.wq_b.out")

            U_woa = fq["RHT"](4096, fq["name_seed"](f"{p}.attn.wo_a.in", args.seed), max_block=128, device=device)
            quant_and_write(f"{p}.attn.wo_a.weight", f"{p}.attn.wo_a", "wo_a_8groups", U_woa, args.code, f"{p}.attn.wo_a.out")

            U_wob = fq["RHT"](8192, fq["name_seed"](f"{p}.attn.wo_b.in", args.seed), max_block=128, device=device)
            quant_and_write(f"{p}.attn.wo_b.weight", f"{p}.attn.wo_b", "split_k", U_wob, args.code, f"{p}.attn.wo_b.out")

            # Reuse exact MoE gate_up input sign_in seed so shared.{w1,w3} fuse cleanly AND share A8 with MoE!
            U_sh = fq["RHT"](5120, fq["name_seed"](f"{p}.ffn.experts.gate_up.in", args.seed), max_block=128, device=device)
            quant_and_write(f"{p}.ffn.shared_experts.w1.weight", f"{p}.ffn.shared_experts.w1", "split_n", U_sh, args.code, f"{p}.ffn.shared_experts.w1.out")
            quant_and_write(f"{p}.ffn.shared_experts.w3.weight", f"{p}.ffn.shared_experts.w3", "split_n", U_sh, args.code, f"{p}.ffn.shared_experts.w3.out")

            U_sh2 = fq["RHT"](2304, fq["name_seed"](f"{p}.ffn.shared_experts.w2.in", args.seed), max_block=128, device=device)
            quant_and_write(f"{p}.ffn.shared_experts.w2.weight", f"{p}.ffn.shared_experts.w2", "split_k", U_sh2, args.code, f"{p}.ffn.shared_experts.w2.out")

        # Shared mtp.0.main_proj [5120, 15360] (evict temporary 900 MiB I_15360 right after)
        U_mp = fq["RHT"](15360, fq["name_seed"]("mtp.0.main_proj.in", args.seed), max_block=128, device=device)
        quant_and_write("mtp.0.main_proj.weight", "mtp.0.main_proj", "replicated", U_mp, main_code, "mtp.0.main_proj.out")
        eye_cache.pop(15360, None)
        torch.cuda.empty_cache()
    finally:
        open_shards.clear()
        eye_cache.clear()

    n0, sz0 = wr0.close()
    n1, sz1 = wr1.close()
    if args.stats_json:
        with open(args.stats_json, "w", encoding="utf-8") as f:
            json.dump({"code": args.code, "main_proj_code": main_code, "linears": stats}, f, indent=2)
    sqnrs = [v["sqnr_db"] for v in stats.values()]
    print(
        f"\n[DONE build-linears in {time.time()-t_all:.1f}s] "
        f"sqnr mean={np.mean(sqnrs):.2f}dB min={np.min(sqnrs):.2f}dB | "
        f"rank0={sz0/(1<<20):.2f} MiB ({n0} keys), rank1={sz1/(1<<20):.2f} MiB ({n1} keys)",
        flush=True,
    )


def _linear_base_prefix(key: str) -> str | None:
    """For `<prefix>|<cols>|<rows>|<suffix>`, return `<prefix>|<cols>|<rows>|`, else None."""
    parts = key.split("|")
    if len(parts) == 4:
        return "|".join(parts[:3]) + "|"
    return None


def cmd_repack(args: argparse.Namespace) -> None:
    """Replace `mtp.*` Q4 routed experts and/or FP8/dense linears covered by one or more `--mtp-sidecar`
    files inside a base TFDSRK01 rank cache (pure stdlib, runnable directly on Strix Halo cluster nodes)."""
    t0 = time.time()
    sc_paths = args.mtp_sidecar if isinstance(args.mtp_sidecar, list) else [args.mtp_sidecar]
    base = TfdsrkReader(Path(args.base_cache))
    scs = [TfdsrkReader(Path(p)) for p in sc_paths]
    out = TfdsrkWriter(Path(args.out))
    sc_keys: set[str] = set()
    replaced_linear_bases: set[str] = set()
    replaced_q4_prefixes: set[str] = set()
    for sc in scs:
        for row in sc.entries:
            k = row[0]
            sc_keys.add(k)
            if k.startswith("mtp.") and ".ffn.fitq2." in k:
                replaced_q4_prefixes.add(k.split(".ffn.fitq2.", 1)[0] + ".ffn.q4.")
            if k.endswith("|fitq_meta_i32"):
                bp = _linear_base_prefix(k)
                if bp is not None:
                    replaced_linear_bases.add(bp)

    dropped = 0
    copied = 0
    added = 0
    try:
        for row in base.entries:
            key = row[0]
            bp = _linear_base_prefix(key)
            if (
                any(key.startswith(pfx) for pfx in replaced_q4_prefixes)
                or key in sc_keys
                or (bp is not None and bp in replaced_linear_bases)
            ):
                dropped += 1
                continue
            out.copy_from(base, key)
            copied += 1
        seen_added: set[str] = set()
        for sc in scs:
            for row in sc.entries:
                if row[0] in seen_added:
                    raise ValueError(f"Duplicate key across sidecars: {row[0]}")
                seen_added.add(row[0])
                out.copy_from(sc, row[0])
                added += 1
        n_ent, total = out.close()
    finally:
        base.close()
        for sc in scs:
            sc.close()
    print(
        f"[repack] {args.out}: {total/(1<<30):.2f} GiB ({n_ent} entries: copied {copied}, "
        f"dropped {dropped} replaced entries, added {added} FITQ2 entries) in {time.time()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize DSpark MTP routed experts & linears to FITQ 2.0 TP=2.")
    ap.add_argument("--self-test", action="store_true", help="Run TP=2 operator parity & repack self-test and exit.")
    ap.add_argument("--fitq2-dir", default="/home/ubuntu/ai/llm/fitq2")
    sub = ap.add_subparsers(dest="cmd")

    p_b = sub.add_parser("build", help="Quantize mtp.{0,1,2}.ffn.experts.{0..127} to FITQ 2.0 TP=2.")
    p_b.add_argument("--in-dir", required=True)
    p_b.add_argument("--gu-code", default="fq2p5")
    p_b.add_argument("--dn-code", default="fq2p5")
    p_b.add_argument("--out-r0", required=True)
    p_b.add_argument("--out-r1", required=True)
    p_b.add_argument("--seed", type=int, default=0)
    p_b.add_argument("--stats-json", default="")

    p_l = sub.add_parser("build-linears", help="Quantize all 37 mtp.* FP8 linears (+ main_proj) to FITQ 2.0 TP=2.")
    p_l.add_argument("--in-dir", required=True)
    p_l.add_argument("--code", default="fq4", help="FITQ 2.0 linear code for mtp.{0,1,2}.* (default: fq4)")
    p_l.add_argument("--main-proj-code", default="", help="Optional override code for mtp.0.main_proj (default: --code)")
    p_l.add_argument("--out-r0", required=True)
    p_l.add_argument("--out-r1", required=True)
    p_l.add_argument("--seed", type=int, default=0)
    p_l.add_argument("--stats-json", default="")

    p_r = sub.add_parser("repack", help="Repack base TFDSRK01 rank cache with one or more FITQ 2.0 MTP sidecars.")
    p_r.add_argument("--base-cache", required=True)
    p_r.add_argument("--mtp-sidecar", action="append", required=True, help="FITQ 2.0 MTP sidecar (may be repeated)")
    p_r.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.self_test:
        cmd_self_test(args)
        return
    if args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "build-linears":
        cmd_build_linears(args)
    elif args.cmd == "repack":
        cmd_repack(args)
    else:
        ap.error("Specify --self-test, build, build-linears, or repack")


if __name__ == "__main__":
    main()
