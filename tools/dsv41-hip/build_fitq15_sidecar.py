#!/usr/bin/env python3
"""Convert a FITQ 2.0.1 DeepSeek-V4.1-Flash overlay folder (`fitq_manifest.json` + `.safetensors`)
into StrixFold TP=2 sidecar rank-cache files (`rank0of2-*.bin`, `rank1of2-*.bin`) in TFDSRK01 format.

Pure Python + NumPy (no torch or safetensors dependency required):
  - Transposes packed tile streams from FITQ 2.0 on-disk `input_major` [K/16, N/16, W]
    to StrixFold `output_major` [N/16, K/16, W].
  - Applies exact TP=2 sharding along N (wq_b, wo_a 8->2x4 groups, shared.w1/w3, head) or
    along K (wo_b, shared.w2, engram.wkv, all exact multiples of rot_in=128).
  - Writes FP32 s_row, LSB-first u32 sign bitmasks, and signed-i8-adjusted c_shift
    (fq3p5: +21.0, fq4: +28.5, fq5: -13.5, fq6: -8.0).

Usage:
  python3 build_fitq15_sidecar.py \\
      --in-dir /path/to/fitq15_pro_safe \\
      --out-dir /path/to/sidecars \\
      --tag fitq15-pro-safe
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

# (fitq_linear_kind_id, tile_words, c_shift_for_signed_i8_sdot4)
CODE_MAP: dict[str, tuple[int, int, float]] = {
    "fq3p5": (2, 28, 21.0),
    "fq4":   (3, 32, 28.5),
    "fq5":   (4, 40, 114.5 - 128.0),  # -13.5 (kernel XORs q with 0x80)
    "fq6":   (5, 48, 120.0 - 128.0),  # -8.0  (kernel XORs q with 0x80)
}


class SafetensorsShard:
    """Minimal zero-copy safetensors reader using mmap."""

    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        hlen = struct.unpack("<Q", self.mm[:8])[0]
        self.header = json.loads(self.mm[8 : 8 + hlen])
        self.data_base = 8 + hlen

    def close(self) -> None:
        self.mm.close()
        self.f.close()

    def raw_bytes(self, name: str) -> bytes:
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return self.mm[self.data_base + lo : self.data_base + hi]


class Fitq2Overlay:
    def __init__(self, folder: Path):
        self.folder = folder
        with open(folder / "fitq_manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.meta = self.manifest["meta"]
        self.tensors = self.manifest["tensors"]
        self.shards = [SafetensorsShard(folder / s["file"]) for s in self.meta["shards"]]

    def close(self) -> None:
        for s in self.shards:
            s.close()

    def part_bytes(self, tname: str, part: str) -> bytes:
        rec = self.tensors[tname]
        st_name = rec["parts"][part]
        return self.shards[rec["shard"]].raw_bytes(st_name)

    def sign_bytes(self, sign_name: str) -> bytes:
        return self.part_bytes(sign_name, "bits")


class TfdsrkWriter:
    """Writes a StrixFold TFDSRK01 sidecar file matching zig/src/families/dsv41/rank_cache.zig."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "wb")
        self.offset = 0
        self.index: list[list] = []

    def add(self, key: str, dtype: str, shape: list[int], raw: bytes) -> None:
        elem_sz = {
            "uint8": 1, "int8": 1, "float8_e4m3fn": 1,
            "float16": 2, "bfloat16": 2, "int16": 2,
            "float32": 4, "int32": 4, "int64": 8,
        }[dtype]
        want = elem_sz
        for d in shape:
            want *= d
        if len(raw) != want:
            raise ValueError(f"{key}: len(raw)={len(raw)} != expected {want} ({dtype} {shape})")
        self.f.write(raw)
        self.index.append([key, dtype, shape, self.offset, len(raw)])
        self.offset += len(raw)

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
        streams_om: np.ndarray,  # uint32 [N/16, K/16, W] output_major
        s_row: np.ndarray,       # float32 [N] (stored as float16 when kind == 0 legacy t4 rot_in=1024)
        sign_in: np.ndarray,     # uint32 [K/32]
        out_signs: np.ndarray | None,  # uint32 [N/32] or None when rot_out <= 1
    ) -> None:
        cs = f"({cols[0]}, {cols[1]})" if cols is not None else "None"
        rs = f"({rows[0]}, {rows[1]})" if rows is not None else "None"
        base = f"{prefix}|{cs}|{rs}|"
        meta_i32 = struct.pack("<5i", kind, n, k, rot_in, rot_out)
        meta_f32 = struct.pack("<2f", float(unit), float(c_shift))
        st_bytes = np.ascontiguousarray(streams_om, dtype="<u4").tobytes()
        sr_dt = "float16" if kind == 0 else "float32"
        sr_bytes = np.ascontiguousarray(s_row, dtype=("<f2" if kind == 0 else "<f4")).tobytes()
        si_bytes = np.ascontiguousarray(sign_in, dtype="<u4").tobytes()

        self.add(base + "fitq_meta_i32", "int32", [5], meta_i32)
        self.add(base + "fitq_meta_f32", "float32", [2], meta_f32)
        self.add(base + "fitq_streams", "uint8", [len(st_bytes)], st_bytes)
        self.add(base + "fitq_s_row", sr_dt, [n], sr_bytes)
        if out_signs is not None:
            os_bytes = np.ascontiguousarray(out_signs, dtype="<u4").tobytes()
            self.add(base + "fitq_out_signs", "uint8", [len(os_bytes)], os_bytes)
        self.add(base + "fitq_sign_in", "uint8", [len(si_bytes)], si_bytes)

    def close(self) -> tuple[int, int]:
        ix_bytes = json.dumps(self.index).encode("ascii")
        data_end = self.offset
        self.f.write(ix_bytes)
        self.f.write(struct.pack("<Q", data_end))
        self.f.write(b"TFDSRK01")
        total = self.f.tell()
        self.f.close()
        return len(self.index), total


def parse_tensor_role(name: str) -> tuple[str, str]:
    """Map FITQ 2.0 weight tensor name to (strixfold_prefix, tp2_mode)."""
    if name == "head.weight":
        return "head", "split_n"
    m = re.fullmatch(r"layers\.(\d+)\.attn\.(wq_a|wkv|wq_b|wo_a|wo_b)\.weight", name)
    if m:
        l, sub = m.group(1), m.group(2)
        prefix = f"layers.{l}.attn.{sub}"
        mode = {
            "wq_a": "replicated",
            "wkv": "replicated",
            "wq_b": "split_n",
            "wo_a": "wo_a_8groups",
            "wo_b": "split_k",
        }[sub]
        return prefix, mode
    m = re.fullmatch(r"layers\.(\d+)\.ffn\.shared_experts\.(w1|w3|w2)\.weight", name)
    if m:
        l, sub = m.group(1), m.group(2)
        prefix = f"layers.{l}.ffn.shared_experts.{sub}"
        mode = "split_k" if sub == "w2" else "split_n"
        return prefix, mode
    m = re.fullmatch(r"layers\.(\d+)\.engram\.wkv\.weight", name)
    if m:
        l = m.group(1)
        return f"layers.{l}.engram.wkv", "split_k"
    raise ValueError(f"Unsupported tensor for TP=2 FITQ 1.5 sidecar: {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build StrixFold TP=2 TFDSRK01 sidecars from a FITQ 2.0.1 overlay.")
    ap.add_argument("--in-dir", type=Path, required=True, help="FITQ 2.0.1 overlay dir containing fitq_manifest.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output dir for rank0of2-*.bin and rank1of2-*.bin")
    ap.add_argument("--tag", type=str, required=True, help="Sidecar tag (e.g. fitq15-pro-safe)")
    ap.add_argument("--skip-engram", action="store_true", help="Skip engram.wkv tensors (leave base FP8)")
    ap.add_argument("--skip-head", action="store_true", help="Skip head.weight (leave base plain8)")
    ap.add_argument("--skip-woa", action="store_true", help="Skip attn.wo_a tensors (leave base t4)")
    args = ap.parse_args()

    t0 = time.time()
    ov = Fitq2Overlay(args.in_dir)
    a8 = ov.meta.get("a8_block_size")
    if a8 != 128:
        raise ValueError(f"Expected a8_block_size=128 in manifest, got {a8!r}")

    p0 = args.out_dir / f"rank0of2-{args.tag}.bin"
    p1 = args.out_dir / f"rank1of2-{args.tag}.bin"
    w = [TfdsrkWriter(p0), TfdsrkWriter(p1)]

    packed_names = sorted(k for k, v in ov.tensors.items() if v.get("kind") == "packed")
    print(f"[build_fitq15_sidecar] Converting {len(packed_names)} packed tensors from {args.in_dir} -> {args.out_dir}", flush=True)

    converted = 0
    for tname in packed_names:
        if args.skip_engram and ".engram.wkv." in tname:
            continue
        if args.skip_head and tname == "head.weight":
            continue
        if args.skip_woa and ".attn.wo_a." in tname:
            continue
        rec = ov.tensors[tname]
        code = rec["code"]
        if code not in CODE_MAP:
            raise ValueError(f"{tname}: unsupported FITQ 2.0 code {code!r}")
        kind, W, c_shift = CODE_MAP[code]
        N, K = int(rec["shape"][0]), int(rec["shape"][1])
        rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])
        unit = float(rec["unit"])
        prefix, mode = parse_tensor_role(tname)
        # FITQ 2.0 fq4 with rot_in=1024 on wo_a (spans 2x 512-dim heads for +3..5 dB SNR over base t4)
        # maps bit-identically onto StrixFold's 2004 us rot1024 t4 decode + BM=128/BN=256 prefill fast path.
        if mode == "wo_a_8groups" and code == "fq4" and rot_in == 1024 and rot_out == 128:
            kind = 0
        elif rot_in != 128 or (rot_out != 128 and rot_out != 1):
            raise ValueError(f"{tname}: expected rot_in=128 and rot_out in (128, 1), got ({rot_in}, {rot_out})")
        if N % 128 != 0 or K % 128 != 0:
            raise ValueError(f"{tname}: shape [{N}, {K}] not divisible by 128")
        if rec.get("tile_order") != "input_major":
            raise ValueError(f"{tname}: expected tile_order='input_major', got {rec.get('tile_order')!r}")

        # Transpose input_major [K/16, N/16, W] -> output_major [N/16, K/16, W]
        st_raw = ov.part_bytes(tname, "streams")
        st_im = np.frombuffer(st_raw, dtype="<u4").reshape(K // 16, N // 16, W)
        st_om = np.ascontiguousarray(st_im.transpose(1, 0, 2))
        s_row = np.frombuffer(ov.part_bytes(tname, "s_row"), dtype="<f4").reshape(N)
        sign_in = np.frombuffer(ov.sign_bytes(rec["sign_in"]), dtype="<u4").reshape(K // 32)
        out_signs = (
            np.frombuffer(ov.part_bytes(tname, "out_signs"), dtype="<u4").reshape(N // 32)
            if rot_out > 1
            else None
        )

        if mode == "replicated":
            for r in (0, 1):
                w[r].add_fitq_linear(
                    prefix, None, None,
                    kind=kind, n=N, k=K, rot_in=rot_in, rot_out=rot_out,
                    unit=unit, c_shift=c_shift,
                    streams_om=st_om, s_row=s_row, sign_in=sign_in, out_signs=out_signs,
                )
        elif mode == "split_n":
            hn = N // 2
            if hn % 128 != 0:
                raise ValueError(f"{tname}: N/2={hn} not divisible by 128")
            ht = hn // 16
            for r in (0, 1):
                c0, c1 = r * hn, (r + 1) * hn
                os_r = out_signs[c0 // 32 : c1 // 32] if out_signs is not None else None
                w[r].add_fitq_linear(
                    prefix, (c0, c1), None,
                    kind=kind, n=hn, k=K, rot_in=rot_in, rot_out=rot_out,
                    unit=unit, c_shift=c_shift,
                    streams_om=st_om[r * ht : (r + 1) * ht, :, :],
                    s_row=s_row[c0:c1],
                    sign_in=sign_in,
                    out_signs=os_r,
                )
        elif mode == "split_k":
            hk = K // 2
            if hk % 128 != 0:
                raise ValueError(f"{tname}: K/2={hk} not divisible by 128")
            ht = hk // 16
            for r in (0, 1):
                k0, k1 = r * hk, (r + 1) * hk
                w[r].add_fitq_linear(
                    prefix, None, (k0, k1),
                    kind=kind, n=N, k=hk, rot_in=rot_in, rot_out=rot_out,
                    unit=unit, c_shift=c_shift,
                    streams_om=st_om[:, r * ht : (r + 1) * ht, :],
                    s_row=s_row,
                    sign_in=sign_in[k0 // 32 : k1 // 32],
                    out_signs=out_signs,
                )
        elif mode == "wo_a_8groups":
            if N != 8192 or K != 4096:
                raise ValueError(f"{tname}: expected wo_a [8192, 4096], got [{N}, {K}]")
            ng = 1024
            gt = ng // 16
            for r in (0, 1):
                for g_loc in range(4):
                    g = r * 4 + g_loc
                    r0, r1 = g * ng, (g + 1) * ng
                    w[r].add_fitq_linear(
                        f"{prefix}.slice.{g}", None, None,
                        kind=kind, n=ng, k=K, rot_in=rot_in, rot_out=rot_out,
                        unit=unit, c_shift=c_shift,
                        streams_om=st_om[g * gt : (g + 1) * gt, :, :],
                        s_row=s_row[r0:r1],
                        sign_in=sign_in,
                        out_signs=out_signs[r0 // 32 : r1 // 32] if out_signs is not None else None,
                    )
        else:
            raise AssertionError(mode)
        converted += 1

    ov.close()
    n0, sz0 = w[0].close()
    n1, sz1 = w[1].close()
    dt = time.time() - t0
    print(
        f"[build_fitq15_sidecar] DONE {converted} tensors in {dt:.2f}s:\n"
        f"  rank0: {p0} ({n0} entries, {sz0 / (1 << 30):.3f} GiB)\n"
        f"  rank1: {p1} ({n1} entries, {sz1 / (1 << 30):.3f} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
