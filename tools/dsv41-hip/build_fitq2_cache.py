#!/usr/bin/env python3
"""Build standalone StrixFold TP=2 rank-cache files (`rank0of2-*.bin`, `rank1of2-*.bin`)
in TFDSRK01 format from any FITQ 2.0 sharded safetensors DeepSeek-V4.1-Flash checkpoint
(e.g. AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw or Morrowmake/...-FITQ2-2.60bpw).

100% Pure Python + NumPy (no torch or safetensors package required):
  - Opens safetensors shards lazily via mmap (unused vision/mtp/engram shards need not exist).
  - Streams layer-by-layer with low host RAM (~3-4 GiB peak).
  - Supports ALL 10 FITQ 2.0 routed MoE codes (fq0p75..fq4) packed with per-expert 40 B
    `tf_ds_fq2_expert_desc` descriptors, FP32 `s_row`, and TP=2 exact sharding (`inter=1152`).
  - Supports ALL 6 FITQ 2.0 Block-128 linear codes (`fq3p5`, `fq4`, `fq5`, `fq5p5`, `fq6`,
    `plain8_b128`), tiling `plain8` as pre-XORed signed int8 `[N/16, K/16, 64]` u32 tiles.
  - Dequantizes `embed.weight` (`int8row`) to BF16 and any tiny packed `idx_wk` (`[128, 512]`)
    to exact BF16 dense via FP64 unrotation.
  - Copies DSpark MTP (`mtp.*`) entries verbatim from existing TP=2 rank caches (`--mtp-rank0/1`)
    so existing Q4_0 + FP8 DSpark speculation works immediately without needing MTP shards.

Usage:
  python3 build_fitq2_cache.py \\
      --in-dir ~/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \\
      --out-rank0 ~/models/tf-port/fitq2-325/rank0/rank-cache/rank0of2-fitq2-325.bin \\
      --out-rank1 ~/models/tf-port/fitq2-325/rank1/rank-cache/rank1of2-fitq2-325.bin \\
      --mtp-rank0 ~/models/tf-port/fitq-1214/rank0/rank-cache/rank0of2-fitq1214.bin \\
      --mtp-rank1 ~/models/tf-port/fitq-1214/rank1/rank-cache/rank1of2-fitq1214.bin
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np

# FITQ 2.0 Block-128 linear codes supported natively by fitq2_linear.hip / weights.zig
# code_name -> (FitqLinearKind id, tile_words, c_shift_for_signed_i8)
LINEAR_CODE_MAP: dict[str, tuple[int, int, float]] = {
    "fq3p5":  (2, 28, 21.0),
    "fq4":    (3, 32, 28.5),
    "fq5":    (4, 40, 114.5 - 128.0),  # -13.5 (kernel XORs q with 0x80)
    "fq6":    (5, 48, 120.0 - 128.0),  # -8.0  (kernel XORs q with 0x80)
    "fq5p5":  (6, 44, 97.5 - 128.0),   # -30.5 (kernel XORs q with 0x80)
    "plain8": (7, 64, 0.0),            # pre-XORed signed int8 tiles [N/16, K/16, 64] u32
}

# FITQ 2.0 Mixed-Code MoE codes supported natively by fitq2_moe.hip (all q <= 57, unsigned == signed i8)
# code_name -> (fitq2_moe code_id, tile_words, centre)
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

FQ2_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
FQ2_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)


def bf16_bytes_to_f32(raw: bytes | memoryview) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view("<f4")


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype("<u2").tobytes()


def sylvester_hadamard(n: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix H_n / sqrt(n) in float64."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


def unpack_signs_f64(bits_bytes: bytes | memoryview, n: int) -> np.ndarray:
    """Unpack LSB-first u32 sign bitmask (bit 1 -> -1.0, bit 0 -> +1.0) to float64[n]."""
    u32 = np.frombuffer(bits_bytes, dtype="<u4")
    idx = np.arange(n, dtype=np.uint32)
    bits = (u32[idx >> 5] >> (idx & np.uint32(31))) & np.uint32(1)
    return np.where(bits != 0, -1.0, 1.0)


def dequant_fq3_packed_to_bf16(
    streams_raw: bytes | memoryview,
    s_row_raw: bytes | memoryview,
    out_signs_raw: bytes | memoryview,
    sign_in_raw: bytes | memoryview,
    n: int,
    k: int,
    rot_in: int,
    rot_out: int,
    unit: float,
) -> bytes:
    """Exact FORMAT.md FP64 dequantization + unrotation of a small `fq3` packed tensor (e.g. idx_wk [128, 512])."""
    nt_k, nt_n = k // 16, n // 16
    st_im = np.frombuffer(streams_raw, dtype="<u4").reshape(nt_k, nt_n, 24)
    s_row = np.frombuffer(s_row_raw, dtype="<f4").astype(np.float64).reshape(n)
    q_full = np.empty((n, k), dtype=np.float64)

    # Decode each 16x16 fq3 tile (V=4, L=32, kS_c=8, f_bits=1, delta=8, W=24 = 16 coarse + 8 fine)
    for tj in range(nt_k):
        for ti in range(nt_n):
            tile = st_im[tj, ti]
            coarse = tile[:16]
            fine = tile[16:24]
            q_tile = np.empty((16, 16), dtype=np.float64)
            for r in range(16):
                w0 = int(coarse[r])
                wm1 = int(coarse[(r - 1) & 15])
                wf = int(fine[r >> 1])
                if r & 1:
                    wf >>= 4
                states = (
                    ((wm1 << 8) | (w0 >> 24)) & 0xFFFFFFFF,
                    ((wm1 << 16) | (w0 >> 16)) & 0xFFFFFFFF,
                    ((wm1 << 24) | (w0 >> 8)) & 0xFFFFFFFF,
                    w0 & 0xFFFFFFFF,
                )
                for s in range(4):
                    a = (states[s] * int(FQ2_K0[s])) & 0xFFFFFFFF
                    cw = ((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
                    fw = (wf >> s) & 0x01010101
                    for e in range(4):
                        c_b = (cw >> (8 * e)) & 0xFF
                        f_b = (fw >> (8 * e)) & 0xFF
                        q_tile[r, 4 * s + e] = float(c_b + 8 * f_b)
            q_full[ti * 16 : (ti + 1) * 16, tj * 16 : (tj + 1) * 16] = q_tile

    w_tilde = ((q_full - 19.0) * float(np.float32(unit))) * s_row[:, None]
    # W = diag(s_out) blockdiag(H_out) W_tilde blockdiag(H_in) diag(s_in)
    if rot_in > 1:
        h_in = sylvester_hadamard(rot_in)
        s_in = unpack_signs_f64(sign_in_raw, k)
        w_tilde = (w_tilde.reshape(n, k // rot_in, rot_in) @ h_in).reshape(n, k) * s_in[None, :]
    if rot_out > 1:
        h_out = sylvester_hadamard(rot_out)
        s_out = unpack_signs_f64(out_signs_raw, n)
        w_tilde = np.einsum("ij,bjk->bik", h_out, w_tilde.reshape(n // rot_out, rot_out, k)).reshape(n, k)
        w_tilde = w_tilde * s_out[:, None]
    return f32_to_bf16_bytes(w_tilde.astype(np.float32))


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

    def raw_view(self, name: str) -> memoryview:
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return memoryview(self.mm)[self.data_base + lo : self.data_base + hi]


class Fitq2Checkpoint:
    """Lazy shard-opening FITQ 2.0 checkpoint reader."""

    def __init__(self, folder: Path):
        self.folder = folder
        with open(folder / "fitq_manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        if self.manifest.get("format") != "FITQ" or self.manifest.get("version") != 2:
            raise ValueError(f"Expected FITQ v2 manifest, got {self.manifest.get('format')}/{self.manifest.get('version')}")
        self.meta = self.manifest["meta"]
        self.tensors = self.manifest["tensors"]
        self.shard_files = [folder / s["file"] for s in self.meta["shards"]]
        self._shards: dict[int, SafetensorsShard] = {}
        with open(folder / "config.json", "r", encoding="utf-8") as f:
            self.config = json.load(f)

    def _get_shard(self, idx: int) -> SafetensorsShard:
        sh = self._shards.get(idx)
        if sh is None:
            p = self.shard_files[idx]
            if not p.exists():
                raise FileNotFoundError(f"Required FITQ 2.0 shard missing: {p}")
            sh = SafetensorsShard(p)
            self._shards[idx] = sh
        return sh

    def evict_unused_shards(self, keep: set[int]) -> None:
        for idx in list(self._shards.keys()):
            if idx not in keep:
                self._shards.pop(idx).close()

    def close(self) -> None:
        for sh in self._shards.values():
            sh.close()
        self._shards.clear()

    def part_view(self, tname: str, part: str) -> memoryview:
        rec = self.tensors[tname]
        st_name = rec["parts"][part]
        return self._get_shard(int(rec["shard"])).raw_view(st_name)

    def sign_view(self, sign_name: str) -> memoryview:
        return self.part_view(sign_name, "bits")


class TfdsrkReader:
    """Read entries from an existing TFDSRK01 file (used to copy DSpark `mtp.*` verbatim)."""

    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        self.size = os.path.getsize(path)
        self.f.seek(self.size - 16)
        ix_off, magic = struct.unpack("<Q8s", self.f.read(16))
        if magic != b"TFDSRK01":
            raise ValueError(f"{path}: bad TFDSRK01 magic {magic!r}")
        self.f.seek(ix_off)
        self.entries: list[list] = json.loads(self.f.read(self.size - 16 - ix_off))
        self.by_key = {e[0]: e for e in self.entries}

    def close(self) -> None:
        self.f.close()

    def copy_entry_to(self, key: str, writer: "TfdsrkWriter") -> None:
        _, dtype, shape, offset, nbytes = self.by_key[key]
        writer.add_from_file(key, dtype, shape, self.f, offset, nbytes)


class TfdsrkWriter:
    """Streaming TFDSRK01 writer matching zig/src/families/dsv41/rank_cache.zig."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "wb", buffering=16 * 1024 * 1024)
        self.offset = 0
        self.index: list[list] = []

    @staticmethod
    def _elem_size(dtype: str) -> int:
        return {
            "uint8": 1, "int8": 1, "float8_e4m3fn": 1,
            "float16": 2, "bfloat16": 2, "int16": 2,
            "float32": 4, "int32": 4, "int64": 8,
        }[dtype]

    def _expect_bytes(self, key: str, dtype: str, shape: list[int], nbytes: int) -> None:
        want = self._elem_size(dtype)
        for d in shape:
            want *= int(d)
        if nbytes != want:
            raise ValueError(f"{key}: nbytes={nbytes} != expected {want} ({dtype} {shape})")

    def add(self, key: str, dtype: str, shape: list[int], raw: bytes | bytearray | memoryview) -> None:
        self._expect_bytes(key, dtype, shape, len(raw))
        self.f.write(raw)
        self.index.append([key, dtype, [int(d) for d in shape], self.offset, len(raw)])
        self.offset += len(raw)

    def add_chunks(self, key: str, dtype: str, shape: list[int], chunks: Iterable[bytes | memoryview]) -> None:
        start = self.offset
        for ch in chunks:
            self.f.write(ch)
            self.offset += len(ch)
        nbytes = self.offset - start
        self._expect_bytes(key, dtype, shape, nbytes)
        self.index.append([key, dtype, [int(d) for d in shape], start, nbytes])

    def add_from_file(self, key: str, dtype: str, shape: list[int], src_f, src_off: int, nbytes: int) -> None:
        self._expect_bytes(key, dtype, shape, nbytes)
        src_f.seek(src_off)
        rem = nbytes
        chunk_sz = 32 * 1024 * 1024
        start = self.offset
        while rem > 0:
            buf = src_f.read(min(rem, chunk_sz))
            if not buf:
                raise EOFError(f"Short read copying {key}")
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
        streams_om: np.ndarray,  # uint32 [N/16, K/16, W] output_major
        s_row: np.ndarray,       # float32 [N]
        sign_in: np.ndarray,     # uint32 [K/32]
        out_signs: np.ndarray | None,
    ) -> None:
        cs = f"({cols[0]}, {cols[1]})" if cols is not None else "None"
        rs = f"({rows[0]}, {rows[1]})" if rows is not None else "None"
        base = f"{prefix}|{cs}|{rs}|"
        meta_i32 = struct.pack("<5i", kind, n, k, rot_in, rot_out)
        meta_f32 = struct.pack("<2f", float(unit), float(c_shift))
        st_bytes = np.ascontiguousarray(streams_om, dtype="<u4").tobytes()
        sr_bytes = np.ascontiguousarray(s_row, dtype="<f4").tobytes()
        si_bytes = np.ascontiguousarray(sign_in, dtype="<u4").tobytes()

        self.add(base + "fitq_meta_i32", "int32", [5], meta_i32)
        self.add(base + "fitq_meta_f32", "float32", [2], meta_f32)
        self.add(base + "fitq_streams", "uint8", [len(st_bytes)], st_bytes)
        self.add(base + "fitq_s_row", "float32", [n], sr_bytes)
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


def load_fitq2_linear_om(ckpt: Fitq2Checkpoint, tname: str) -> tuple[int, int, int, int, int, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Load a FITQ 2.0 `packed` or `plain8` linear tensor and convert to output_major u32 tiles [N/16, K/16, W]."""
    rec = ckpt.tensors[tname]
    rec_kind = rec["kind"]
    N, K = int(rec["shape"][0]), int(rec["shape"][1])
    rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])
    if rot_in != 128 or (rot_out != 128 and rot_out != 1):
        raise ValueError(f"{tname}: expected rot_in=128 and rot_out in (128, 1), got ({rot_in}, {rot_out})")
    if N % 128 != 0 or K % 128 != 0:
        raise ValueError(f"{tname}: shape [{N}, {K}] not divisible by 128")

    s_row = np.frombuffer(ckpt.part_view(tname, "s_row"), dtype="<f4").reshape(N)
    sign_in = np.frombuffer(ckpt.sign_view(rec["sign_in"]), dtype="<u4").reshape(K // 32)
    out_signs = (
        np.frombuffer(ckpt.part_view(tname, "out_signs"), dtype="<u4").reshape(N // 32)
        if rot_out > 1
        else None
    )

    if rec_kind == "plain8":
        kind_id, W, c_shift = LINEAR_CODE_MAP["plain8"]
        unit = 1.0
        u8 = np.frombuffer(ckpt.part_view(tname, "u8"), dtype=np.uint8).reshape(N, K)
        # Pre-XOR with 0x80 -> signed int8, tiled [N/16, K/16, 16, 16] viewed as [N/16, K/16, 64] u32
        q_s8 = np.bitwise_xor(u8, np.uint8(0x80))
        st_om = np.ascontiguousarray(
            q_s8.reshape(N // 16, 16, K // 16, 16).transpose(0, 2, 1, 3)
        ).view("<u4").reshape(N // 16, K // 16, W)
        return kind_id, N, K, rot_in, rot_out, unit, c_shift, st_om, s_row, sign_in, out_signs

    if rec_kind == "packed":
        code = rec["code"]
        if code not in LINEAR_CODE_MAP:
            raise ValueError(f"{tname}: unsupported linear code {code!r}")
        kind_id, W, c_shift = LINEAR_CODE_MAP[code]
        if rec.get("tile_order") != "input_major":
            raise ValueError(f"{tname}: expected tile_order='input_major', got {rec.get('tile_order')!r}")
        unit = float(rec["unit"])
        st_im = np.frombuffer(ckpt.part_view(tname, "streams"), dtype="<u4").reshape(K // 16, N // 16, W)
        st_om = np.ascontiguousarray(st_im.transpose(1, 0, 2))
        return kind_id, N, K, rot_in, rot_out, unit, c_shift, st_om, s_row, sign_in, out_signs

    raise ValueError(f"{tname}: unsupported tensor kind {rec_kind!r}")


def write_linear_tp2(
    ckpt: Fitq2Checkpoint,
    writers: dict[int, TfdsrkWriter],
    tname: str,
    prefix: str,
    mode: str,
) -> None:
    """Shard and write one FITQ 2.0 linear projection into requested TP=2 rank caches."""
    kind_id, N, K, rot_in, rot_out, unit, c_shift, st_om, s_row, sign_in, out_signs = load_fitq2_linear_om(ckpt, tname)
    if mode == "replicated":
        for r, w in writers.items():
            w.add_fitq_linear(
                prefix, None, None,
                kind=kind_id, n=N, k=K, rot_in=rot_in, rot_out=rot_out,
                unit=unit, c_shift=c_shift,
                streams_om=st_om, s_row=s_row, sign_in=sign_in, out_signs=out_signs,
            )
    elif mode == "split_n":
        hn = N // 2
        if hn % 128 != 0:
            raise ValueError(f"{tname}: N/2={hn} not divisible by 128")
        ht = hn // 16
        for r, w in writers.items():
            c0, c1 = r * hn, (r + 1) * hn
            os_r = out_signs[c0 // 32 : c1 // 32] if out_signs is not None else None
            w.add_fitq_linear(
                prefix, (c0, c1), None,
                kind=kind_id, n=hn, k=K, rot_in=rot_in, rot_out=rot_out,
                unit=unit, c_shift=c_shift,
                streams_om=st_om[r * ht : (r + 1) * ht, :, :],
                s_row=s_row[c0:c1], sign_in=sign_in, out_signs=os_r,
            )
    elif mode == "split_k":
        hk = K // 2
        if hk % 128 != 0:
            raise ValueError(f"{tname}: K/2={hk} not divisible by 128")
        ht = hk // 16
        for r, w in writers.items():
            k0, k1 = r * hk, (r + 1) * hk
            w.add_fitq_linear(
                prefix, None, (k0, k1),
                kind=kind_id, n=N, k=hk, rot_in=rot_in, rot_out=rot_out,
                unit=unit, c_shift=c_shift,
                streams_om=st_om[:, r * ht : (r + 1) * ht, :],
                s_row=s_row, sign_in=sign_in[k0 // 32 : k1 // 32], out_signs=out_signs,
            )
    elif mode == "wo_a_8groups":
        if N != 8192 or K != 4096:
            raise ValueError(f"{tname}: expected wo_a [8192, 4096], got [{N}, {K}]")
        ng = 1024
        gt = ng // 16
        for r, w in writers.items():
            for g_loc in range(4):
                g = r * 4 + g_loc
                r0, r1 = g * ng, (g + 1) * ng
                w.add_fitq_linear(
                    f"{prefix}.slice.{g}", None, None,
                    kind=kind_id, n=ng, k=K, rot_in=rot_in, rot_out=rot_out,
                    unit=unit, c_shift=c_shift,
                    streams_om=st_om[g * gt : (g + 1) * gt, :, :],
                    s_row=s_row[r0:r1], sign_in=sign_in,
                    out_signs=out_signs[r0 // 32 : r1 // 32] if out_signs is not None else None,
                )
    else:
        raise ValueError(f"Unknown sharding mode {mode!r}")


def write_exact_tensor(
    ckpt: Fitq2Checkpoint,
    writers: dict[int, TfdsrkWriter],
    tname: str,
    cache_key: str,
    target_dtype: str,
) -> None:
    rec = ckpt.tensors[tname]
    if rec.get("kind") != "exact":
        raise ValueError(f"{tname}: expected exact, got {rec.get('kind')!r}")
    src_dt = rec["dtype"]
    shape = [int(d) for d in rec["shape"]]
    raw = ckpt.part_view(tname, "data")

    if target_dtype == "bfloat16":
        if src_dt == "BF16":
            out = bytes(raw)
        elif src_dt == "F32":
            out = f32_to_bf16_bytes(np.frombuffer(raw, dtype="<f4"))
        else:
            raise ValueError(f"{tname}: cannot convert {src_dt} -> bfloat16")
    elif target_dtype == "float32":
        if src_dt == "F32":
            out = bytes(raw)
        elif src_dt == "BF16":
            out = bf16_bytes_to_f32(raw).tobytes()
        elif src_dt == "F16":
            out = np.frombuffer(raw, dtype="<f2").astype("<f4").tobytes()
        else:
            raise ValueError(f"{tname}: cannot convert {src_dt} -> float32")
    elif target_dtype == "float16":
        if src_dt == "F16":
            out = bytes(raw)
        elif src_dt == "BF16":
            out = bf16_bytes_to_f32(raw).astype("<f2").tobytes()
        elif src_dt == "F32":
            out = np.frombuffer(raw, dtype="<f4").astype("<f2").tobytes()
        else:
            raise ValueError(f"{tname}: cannot convert {src_dt} -> float16")
    else:
        raise ValueError(f"Unsupported target_dtype {target_dtype!r}")

    for w in writers.values():
        w.add(cache_key, target_dtype, shape, out)


def write_embed_bf16(
    ckpt: Fitq2Checkpoint,
    writers: dict[int, TfdsrkWriter],
    mtp_readers: dict[int, TfdsrkReader],
    keep_bf16_embed: bool,
    int8_embed: bool = True,
) -> None:
    if keep_bf16_embed and mtp_readers:
        for r, w in writers.items():
            mtp_readers[r].copy_entry_to("embed.weight|None", w)
        return

    rec = ckpt.tensors["embed.weight"]
    shape = [int(d) for d in rec["shape"]]
    V, D = shape
    if rec["kind"] == "exact":
        write_exact_tensor(ckpt, writers, "embed.weight", "embed.weight|None", "bfloat16")
        return
    if rec["kind"] != "int8row":
        raise ValueError(f"embed.weight: unexpected kind {rec['kind']!r}")

    if int8_embed:
        u8_view = ckpt.part_view("embed.weight", "u8")
        sc_view = ckpt.part_view("embed.weight", "scale")
        for w in writers.values():
            w.add("embed.weight.q|None", "uint8", [V, D], u8_view)
            w.add("embed.weight.scales|None", "float16", [V], sc_view)
        return

    u8 = np.frombuffer(ckpt.part_view("embed.weight", "u8"), dtype=np.uint8).reshape(V, D)
    sc = np.frombuffer(ckpt.part_view("embed.weight", "scale"), dtype="<f2").reshape(V)

    def gen_chunks() -> Iterable[bytes]:
        step = 4096
        for r0 in range(0, V, step):
            r1 = min(V, r0 + step)
            q = u8[r0:r1].astype(np.int16) - np.int16(128)
            w_f32 = q.astype(np.float32) * sc[r0:r1].astype(np.float32)[:, None]
            yield f32_to_bf16_bytes(w_f32)

    # Stream directly to each writer (avoid holding 1.32 GiB in RAM)
    if len(writers) == 1:
        only_w = next(iter(writers.values()))
        only_w.add_chunks("embed.weight|None", "bfloat16", [V, D], gen_chunks())
    else:
        starts = {r: w.offset for r, w in writers.items()}
        for ch in gen_chunks():
            for w in writers.values():
                w.f.write(ch)
                w.offset += len(ch)
        for r, w in writers.items():
            nbytes = w.offset - starts[r]
            w._expect_bytes("embed.weight|None", "bfloat16", [V, D], nbytes)
            w.index.append(["embed.weight|None", "bfloat16", [V, D], starts[r], nbytes])


def write_layer_fitq2_experts(
    ckpt: Fitq2Checkpoint,
    writers: dict[int, TfdsrkWriter],
    layer_idx: int,
    n_experts: int,
    d: int,
    inter_full: int,
) -> dict[str, int]:
    """Convert one layer's 384 FITQ 2.0 mixed-code routed experts into TP=2 `layers.{l}.ffn.fitq2.*` entries."""
    p = f"layers.{layer_idx}"
    inter = inter_full // 2  # TP=2: 2304 -> 1152
    if inter % 128 != 0 or d % 128 != 0:
        raise ValueError(f"Unsupported TP=2 expert dims d={d}, inter={inter}")

    # Shared gate_up sign_in (640 B = d/32 u32 words)
    gu0 = ckpt.tensors[f"{p}.ffn.experts.0.gate_up"]
    gu_si_name = gu0["sign_in"]
    gu_si_bytes = bytes(ckpt.sign_view(gu_si_name))
    if len(gu_si_bytes) != (d // 32) * 4:
        raise ValueError(f"{p}: bad gu_sign_in len {len(gu_si_bytes)}")

    # Pre-scan metadata for all experts in this layer to compute exact word offsets & validate
    ht_i = inter // 16  # 72 tiles
    nt_d = d // 16      # 320 tiles
    ht_i_full = inter_full // 16  # 144 tiles

    desc_bytes = {r: bytearray(n_experts * 40) for r in writers}
    gu_s_row = {r: np.empty((n_experts, 2 * inter), dtype="<f4") for r in writers}
    gu_out_signs = {r: np.empty((n_experts, (2 * inter) // 32), dtype="<u4") for r in writers}
    dn_sign_in = {r: np.empty((n_experts, inter // 32), dtype="<u4") for r in writers}
    dn_s_row = {r: np.empty((n_experts, d), dtype="<f4") for r in writers}
    dn_out_signs = {r: np.empty((n_experts, d // 32), dtype="<u4") for r in writers}

    gu_word_off = 0
    dn_word_off = 0
    code_hist: dict[str, int] = {}
    exp_meta: list[tuple[str, str, int, int, int, int, float, float]] = []

    for e in range(n_experts):
        gu_name = f"{p}.ffn.experts.{e}.gate_up"
        dn_name = f"{p}.ffn.experts.{e}.down"
        gu_rec = ckpt.tensors[gu_name]
        dn_rec = ckpt.tensors[dn_name]
        if gu_rec["sign_in"] != gu_si_name:
            raise ValueError(f"{gu_name}: sign_in {gu_rec['sign_in']!r} != shared {gu_si_name!r}")
        if gu_rec["rot_in"] != 128 or gu_rec["rot_out"] != 128 or dn_rec["rot_in"] != 128 or dn_rec["rot_out"] != 128:
            raise ValueError(f"{p} expert {e}: expected rot_in=rot_out=128")
        gc_name, dc_name = gu_rec["code"], dn_rec["code"]
        if gc_name not in MOE_CODE_MAP or dc_name not in MOE_CODE_MAP:
            raise ValueError(f"{p} expert {e}: unsupported MoE code ({gc_name!r}, {dc_name!r})")
        gc_id, gw, gc_ctr = MOE_CODE_MAP[gc_name]
        dc_id, dw, dc_ctr = MOE_CODE_MAP[dc_name]
        gu_unit = float(gu_rec["unit"])
        dn_unit = float(dn_rec["unit"])
        code_hist[gc_name] = code_hist.get(gc_name, 0) + 1
        code_hist[dc_name] = code_hist.get(dc_name, 0) + 1

        packed_desc = struct.pack(
            "<QQffffII",
            gu_word_off, dn_word_off,
            gu_unit, dn_unit,
            gc_ctr, dc_ctr,
            gc_id, dc_id,
        )
        for r in writers:
            desc_bytes[r][e * 40 : (e + 1) * 40] = packed_desc

        gu_word_off += (2 * ht_i) * nt_d * gw
        dn_word_off += nt_d * ht_i * dw
        exp_meta.append((gu_name, dn_name, gc_id, gw, dc_id, dw, gu_unit, dn_unit))

        # Populate small stacked metadata arrays
        gsr = np.frombuffer(ckpt.part_view(gu_name, "s_row"), dtype="<f4").reshape(2 * inter_full)
        gos = np.frombuffer(ckpt.part_view(gu_name, "out_signs"), dtype="<u4").reshape((2 * inter_full) // 32)
        dsr = np.frombuffer(ckpt.part_view(dn_name, "s_row"), dtype="<f4").reshape(d)
        dos = np.frombuffer(ckpt.part_view(dn_name, "out_signs"), dtype="<u4").reshape(d // 32)
        dsi = np.frombuffer(ckpt.sign_view(dn_rec["sign_in"]), dtype="<u4").reshape(inter_full // 32)

        w_half = inter // 32  # 36 u32 words
        w_full = inter_full // 32  # 72 u32 words
        for r in writers:
            gu_s_row[r][e, :inter] = gsr[r * inter : (r + 1) * inter]
            gu_s_row[r][e, inter:] = gsr[inter_full + r * inter : inter_full + (r + 1) * inter]
            gu_out_signs[r][e, :w_half] = gos[r * w_half : (r + 1) * w_half]
            gu_out_signs[r][e, w_half:] = gos[w_full + r * w_half : w_full + (r + 1) * w_half]
            dn_sign_in[r][e, :] = dsi[r * w_half : (r + 1) * w_half]
            dn_s_row[r][e, :] = dsr
            dn_out_signs[r][e, :] = dos

    # Write small metadata entries first
    meta_i32 = struct.pack("<4i", 0, n_experts, d, inter)
    for r, w in writers.items():
        w.add(f"{p}.ffn.fitq2.meta_i32|None", "int32", [4], meta_i32)
        w.add(f"{p}.ffn.fitq2.desc|None", "uint8", [n_experts * 40], desc_bytes[r])
        w.add(f"{p}.ffn.fitq2.gu_sign_in|None", "uint8", [len(gu_si_bytes)], gu_si_bytes)
        w.add(f"{p}.ffn.fitq2.gu_s_row|None", "float32", [n_experts, 2 * inter], gu_s_row[r].tobytes())
        w.add(f"{p}.ffn.fitq2.gu_out_signs|None", "uint8", [gu_out_signs[r].nbytes], gu_out_signs[r].tobytes())

    # Stream packed gu_streams directly to disk (one expert at a time -> ~6 MiB working buffer!)
    gu_total_bytes = gu_word_off * 4
    gu_starts = {r: w.offset for r, w in writers.items()}
    for e in range(n_experts):
        gu_name, _, _, gw, _, _, _, _ = exp_meta[e]
        st_im = np.frombuffer(ckpt.part_view(gu_name, "streams"), dtype="<u4").reshape(nt_d, 2 * ht_i_full, gw)
        for r, w in writers.items():
            # Gate half [r*ht_i .. (r+1)*ht_i) + Up half [ht_i_full+r*ht_i .. ht_i_full+(r+1)*ht_i)
            g_om = np.ascontiguousarray(st_im[:, r * ht_i : (r + 1) * ht_i, :].transpose(1, 0, 2))
            u_om = np.ascontiguousarray(st_im[:, ht_i_full + r * ht_i : ht_i_full + (r + 1) * ht_i, :].transpose(1, 0, 2))
            w.f.write(g_om.tobytes())
            w.f.write(u_om.tobytes())
            w.offset += g_om.nbytes + u_om.nbytes
    for r, w in writers.items():
        nbytes = w.offset - gu_starts[r]
        w._expect_bytes(f"{p}.ffn.fitq2.gu_streams|None", "uint8", [gu_total_bytes], nbytes)
        w.index.append([f"{p}.ffn.fitq2.gu_streams|None", "uint8", [gu_total_bytes], gu_starts[r], nbytes])

    for r, w in writers.items():
        w.add(f"{p}.ffn.fitq2.down_sign_in|None", "uint8", [dn_sign_in[r].nbytes], dn_sign_in[r].tobytes())
        w.add(f"{p}.ffn.fitq2.down_s_row|None", "float32", [n_experts, d], dn_s_row[r].tobytes())
        w.add(f"{p}.ffn.fitq2.down_out_signs|None", "uint8", [dn_out_signs[r].nbytes], dn_out_signs[r].tobytes())

    # Stream packed down_streams directly to disk (K-sharded [r*ht_i .. (r+1)*ht_i))
    dn_total_bytes = dn_word_off * 4
    dn_starts = {r: w.offset for r, w in writers.items()}
    for e in range(n_experts):
        _, dn_name, _, _, _, dw, _, _ = exp_meta[e]
        st_im = np.frombuffer(ckpt.part_view(dn_name, "streams"), dtype="<u4").reshape(ht_i_full, nt_d, dw)
        for r, w in writers.items():
            d_om = np.ascontiguousarray(st_im[r * ht_i : (r + 1) * ht_i, :, :].transpose(1, 0, 2))
            w.f.write(d_om.tobytes())
            w.offset += d_om.nbytes
    for r, w in writers.items():
        nbytes = w.offset - dn_starts[r]
        w._expect_bytes(f"{p}.ffn.fitq2.down_streams|None", "uint8", [dn_total_bytes], nbytes)
        w.index.append([f"{p}.ffn.fitq2.down_streams|None", "uint8", [dn_total_bytes], dn_starts[r], nbytes])

    return code_hist


def export_gate_bias_vl_safetensors(ckpt: Fitq2Checkpoint, out_path: Path, n_layers: int) -> None:
    """Export `*.ffn.gate.bias_vl` (40 main + any mtp layers) as an 8B-aligned safetensors file."""
    bvl_names = sorted(k for k in ckpt.tensors if k.endswith(".ffn.gate.bias_vl"))
    if not bvl_names:
        raise ValueError("No *.ffn.gate.bias_vl tensors found in FITQ 2.0 checkpoint")
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    off = 0
    for tname in bvl_names:
        rec = ckpt.tensors[tname]
        raw = bytes(ckpt.part_view(tname, "data"))
        dt = rec.get("dtype", "F32")
        elem_sz = {"F32": 4, "BF16": 2, "F16": 2}.get(dt, 4)
        n = len(raw) // elem_sz
        header[tname] = {"dtype": dt, "shape": [n], "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    os.replace(tmp_path, out_path)


def write_engram_fitq_json(ckpt: Fitq2Checkpoint, out_path: Path) -> None:
    """Write an `engram_fitq.json` pointing directly into FITQ 2.0 safetensors shards (00064/00065).
    Works as-is or as input to `extract_engram_rank.py` for 4K-aligned half-size per-rank extraction."""
    layers_obj: dict[str, dict] = {}
    for layer_id in (1, 14):
        tname = f"layers.{layer_id}.engram.embed.weight"
        if tname not in ckpt.tensors:
            continue
        rec = ckpt.tensors[tname]
        sidx = int(rec["shard"])
        spath = ckpt.shard_files[sidx].resolve()
        if not spath.exists():
            raise FileNotFoundError(f"Engram shard missing: {spath}")
        with open(spath, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        data_base = 8 + hlen
        u8_off = data_base + int(hdr[rec["parts"]["u8"]]["data_offsets"][0])
        sc_off = data_base + int(hdr[rec["parts"]["scale"]]["data_offsets"][0])
        rows, cols = int(rec["shape"][0]), int(rec["shape"][1])
        layers_obj[str(layer_id)] = {
            "path_w": str(spath),
            "base_w": u8_off,
            "row_w": cols,
            "path_s": str(spath),
            "base_s": sc_off,
            "row_s": 2,
            "rows": rows,
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"format": "int8row", "layers": layers_obj}, f, indent=2)
        f.write("\n")


def run_self_test() -> None:
    """Verify plain8 tiling, fq3 FP64 unrotation, and 40-byte ExpertDesc layout."""
    # 1. Verify plain8 tiling matches [N/16, K/16, 16, 16] row-major signed int8
    N, K = 32, 32
    u8 = np.arange(N * K, dtype=np.uint32).reshape(N, K) % 256
    u8 = u8.astype(np.uint8)
    q_s8 = np.bitwise_xor(u8, np.uint8(0x80))
    st_om = np.ascontiguousarray(q_s8.reshape(N // 16, 16, K // 16, 16).transpose(0, 2, 1, 3)).view("<u4").reshape(N // 16, K // 16, 64)
    for ti in range(N // 16):
        for tj in range(K // 16):
            tile_bytes = st_om[ti, tj].view(np.int8).reshape(16, 16)
            want = u8[ti * 16 : (ti + 1) * 16, tj * 16 : (tj + 1) * 16].astype(np.int16) - 128
            assert np.array_equal(tile_bytes, want), "plain8 tile mismatch!"

    # 2. Verify fq3 unrotation W @ x == s_out * H_out @ (W_tilde @ (H_in @ (s_in * x)))
    rng = np.random.default_rng(42)
    n_t, k_t = 128, 256
    st_im = rng.integers(0, 0xFFFFFFFF, size=(k_t // 16, n_t // 16, 24), dtype=np.uint32)
    sr = rng.uniform(0.5, 1.5, size=n_t).astype("<f4")
    si = rng.integers(0, 0xFFFFFFFF, size=k_t // 32, dtype="<u4")
    os_ = rng.integers(0, 0xFFFFFFFF, size=n_t // 32, dtype="<u4")
    bf16_b = dequant_fq3_packed_to_bf16(st_im.tobytes(), sr.tobytes(), os_.tobytes(), si.tobytes(), n_t, k_t, 128, 128, 0.14904827)
    w_rec = bf16_bytes_to_f32(bf16_b).reshape(n_t, k_t).astype(np.float64)
    # Recompute directly via operator chain on random vector x
    x = rng.standard_normal(k_t)
    h128 = sylvester_hadamard(128)
    s_in = unpack_signs_f64(si.tobytes(), k_t)
    s_out = unpack_signs_f64(os_.tobytes(), n_t)
    x_rot = ((x * s_in).reshape(k_t // 128, 128) @ h128).reshape(k_t)
    # Check W_tilde via dequant with rot_in=1, rot_out=1
    bf16_wt = dequant_fq3_packed_to_bf16(st_im.tobytes(), sr.tobytes(), os_.tobytes(), si.tobytes(), n_t, k_t, 1, 1, 0.14904827)
    wt_f64 = bf16_bytes_to_f32(bf16_wt).reshape(n_t, k_t).astype(np.float64)
    y_op = s_out * (h128 @ (wt_f64 @ x_rot))
    y_mat = w_rec @ x
    rel = np.linalg.norm(y_op - y_mat) / np.linalg.norm(y_op)
    assert rel < 5e-3, f"fq3 operator parity failed: rel={rel}"

    # 3. Verify ExpertDesc struct packing size = 40 bytes
    d40 = struct.pack("<QQffffII", 123, 456, 0.15, 0.12, 15.0, 28.5, 4, 10)
    assert len(d40) == 40
    print(f"[self-test] PASS (plain8 tile exact, fq3 unrot rel_err={rel:.2e}, ExpertDesc=40B)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build StrixFold TP=2 TFDSRK01 rank caches from a FITQ 2.0 checkpoint.")
    ap.add_argument("--self-test", action="store_true", help="Run internal format/math self-tests and exit.")
    ap.add_argument("--in-dir", type=Path, help="FITQ 2.0 checkpoint dir containing fitq_manifest.json & config.json")
    ap.add_argument("--out-rank0", type=Path, help="Output path for rank 0 TFDSRK01 rank cache")
    ap.add_argument("--out-rank1", type=Path, help="Output path for rank 1 TFDSRK01 rank cache")
    ap.add_argument("--mtp-rank0", type=Path, help="Existing rank 0 TFDSRK01 cache to copy `mtp.*` DSpark weights from")
    ap.add_argument("--mtp-rank1", type=Path, help="Existing rank 1 TFDSRK01 cache to copy `mtp.*` DSpark weights from")
    ap.add_argument("--keep-bf16-embed", action="store_true", help="Copy lossless BF16 embed.weight from --mtp-rank* instead of int8row")
    ap.add_argument("--bf16-embed", action="store_true", help="Dequantize int8row embed.weight to BF16 (legacy; +631 MiB/node) instead of native int8row")
    ap.add_argument("--export-gate-bias-vl", type=Path, help="Optional output path for gate_bias_vl.safetensors")
    ap.add_argument("--write-engram-json", type=Path, help="Write engram_fitq.json pointing at FITQ 2.0 table shards (00064/00065)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.write_engram_json and not args.out_rank0 and not args.out_rank1:
        if not args.in_dir:
            ap.error("--in-dir is required with --write-engram-json")
        ckpt = Fitq2Checkpoint(args.in_dir)
        try:
            write_engram_fitq_json(ckpt, args.write_engram_json)
        finally:
            ckpt.close()
        print(f"[build_fitq2_cache] Wrote {args.write_engram_json}", flush=True)
        return

    if not args.in_dir or (not args.out_rank0 and not args.out_rank1):
        ap.error("--in-dir and at least one of --out-rank0 / --out-rank1 are required")

    t0 = time.time()
    ckpt = Fitq2Checkpoint(args.in_dir)
    a8 = ckpt.meta.get("a8_block_size", 128)
    if a8 != 128:
        raise ValueError(f"Expected a8_block_size=128, got {a8!r}")

    cfg = ckpt.config.get("text_config", ckpt.config)
    n_layers = int(cfg["num_hidden_layers"])
    d = int(cfg["hidden_size"])
    n_experts = int(cfg["n_routed_experts"])
    inter_full = int(cfg["moe_intermediate_size"])
    print(f"[build_fitq2_cache] Opening {args.in_dir}: layers={n_layers}, d={d}, experts={n_experts}, inter_full={inter_full} -> TP=2 inter={inter_full // 2}", flush=True)

    writers: dict[int, TfdsrkWriter] = {}
    mtp_readers: dict[int, TfdsrkReader] = {}
    if args.out_rank0:
        writers[0] = TfdsrkWriter(args.out_rank0)
        if args.mtp_rank0:
            mtp_readers[0] = TfdsrkReader(args.mtp_rank0)
    if args.out_rank1:
        writers[1] = TfdsrkWriter(args.out_rank1)
        if args.mtp_rank1:
            mtp_readers[1] = TfdsrkReader(args.mtp_rank1)

    try:
        # 1. Global tensors: embed, norm, head
        print("[build_fitq2_cache] Writing embed.weight, norm.weight, head...", flush=True)
        write_embed_bf16(ckpt, writers, mtp_readers, args.keep_bf16_embed, int8_embed=not args.bf16_embed)
        write_exact_tensor(ckpt, writers, "norm.weight", "norm.weight|None", "bfloat16")
        write_linear_tp2(ckpt, writers, "head.weight", "head", "split_n")

        if args.export_gate_bias_vl:
            export_gate_bias_vl_safetensors(ckpt, args.export_gate_bias_vl, n_layers)
            print(f"[build_fitq2_cache] Exported {args.export_gate_bias_vl}", flush=True)
        if args.write_engram_json:
            write_engram_fitq_json(ckpt, args.write_engram_json)
            print(f"[build_fitq2_cache] Wrote {args.write_engram_json}", flush=True)

        # 2. All transformer layers (0 .. n_layers - 1)
        total_code_hist: dict[str, int] = {}
        for l in range(n_layers):
            tl = time.time()
            p = f"layers.{l}"
            for part in ("fn", "scale", "base"):
                write_exact_tensor(ckpt, writers, f"{p}.hc_attn_{part}", f"{p}.hc_attn_{part}|torch.float32", "float32")
                write_exact_tensor(ckpt, writers, f"{p}.hc_ffn_{part}", f"{p}.hc_ffn_{part}|torch.float32", "float32")
            write_exact_tensor(ckpt, writers, f"{p}.attn_norm.weight", f"{p}.attn_norm.weight|None", "bfloat16")
            write_exact_tensor(ckpt, writers, f"{p}.ffn_norm.weight", f"{p}.ffn_norm.weight|None", "bfloat16")

            write_linear_tp2(ckpt, writers, f"{p}.attn.wq_a.weight", f"{p}.attn.wq_a", "replicated")
            write_exact_tensor(ckpt, writers, f"{p}.attn.q_norm.weight", f"{p}.attn.q_norm.weight|None", "bfloat16")
            write_linear_tp2(ckpt, writers, f"{p}.attn.wq_b.weight", f"{p}.attn.wq_b", "split_n")
            write_linear_tp2(ckpt, writers, f"{p}.attn.wkv.weight", f"{p}.attn.wkv", "replicated")
            write_exact_tensor(ckpt, writers, f"{p}.attn.kv_norm.weight", f"{p}.attn.kv_norm.weight|None", "bfloat16")
            write_exact_tensor(ckpt, writers, f"{p}.attn.attn_sink", f"{p}.attn.attn_sink|torch.float32", "float32")
            write_linear_tp2(ckpt, writers, f"{p}.attn.wo_a.weight", f"{p}.attn.wo_a", "wo_a_8groups")
            write_linear_tp2(ckpt, writers, f"{p}.attn.wo_b.weight", f"{p}.attn.wo_b", "split_k")

            # Optional compressor (kv_sources)
            if f"{p}.attn.compressor.wkv.weight" in ckpt.tensors:
                write_exact_tensor(ckpt, writers, f"{p}.attn.compressor.wkv.weight", f"{p}.attn.compressor.wkv|None|None|dense", "bfloat16")
                write_exact_tensor(ckpt, writers, f"{p}.attn.compressor.norm.weight", f"{p}.attn.compressor.norm.weight|None", "bfloat16")
                if f"{p}.attn.compressor.wgate.weight" in ckpt.tensors:
                    write_exact_tensor(ckpt, writers, f"{p}.attn.compressor.wgate.weight", f"{p}.attn.compressor.wgate|None|None|dense", "bfloat16")

            # Optional indexer (index_sources)
            if f"{p}.attn.indexer.wq_b.weight" in ckpt.tensors:
                write_linear_tp2(ckpt, writers, f"{p}.attn.indexer.wq_b.weight", f"{p}.attn.indexer.wq_b", "replicated")
                write_exact_tensor(ckpt, writers, f"{p}.attn.indexer.weights_proj.weight", f"{p}.attn.indexer.weights_proj.weight|torch.float32", "float32")
                wk_name = f"{p}.attn.indexer.wk.weight"
                if wk_name in ckpt.tensors:
                    wk_rec = ckpt.tensors[wk_name]
                    if wk_rec["kind"] == "exact":
                        write_exact_tensor(ckpt, writers, wk_name, f"{p}.attn.indexer.wk|None|None|dense", "bfloat16")
                    elif wk_rec["kind"] == "packed" and wk_rec["code"] == "fq3":
                        wn, wk = int(wk_rec["shape"][0]), int(wk_rec["shape"][1])
                        bf16_raw = dequant_fq3_packed_to_bf16(
                            ckpt.part_view(wk_name, "streams"),
                            ckpt.part_view(wk_name, "s_row"),
                            ckpt.part_view(wk_name, "out_signs"),
                            ckpt.sign_view(wk_rec["sign_in"]),
                            wn, wk, int(wk_rec["rot_in"]), int(wk_rec["rot_out"]), float(wk_rec["unit"]),
                        )
                        for w in writers.values():
                            w.add(f"{p}.attn.indexer.wk|None|None|dense", "bfloat16", [wn, wk], bf16_raw)
                    else:
                        raise ValueError(f"{wk_name}: unexpected kind/code {wk_rec.get('kind')}/{wk_rec.get('code')}")
                    write_exact_tensor(ckpt, writers, f"{p}.attn.indexer.k_norm.weight", f"{p}.attn.indexer.k_norm.weight|None", "bfloat16")

            # Gate + FITQ 2.0 mixed-code routed experts + shared experts
            write_exact_tensor(ckpt, writers, f"{p}.ffn.gate.weight", f"{p}.ffn.gate.weight|torch.float16", "float16")
            write_exact_tensor(ckpt, writers, f"{p}.ffn.gate.bias", f"{p}.ffn.gate.bias|torch.float32", "float32")
            hist = write_layer_fitq2_experts(ckpt, writers, l, n_experts, d, inter_full)
            for k_c, v_c in hist.items():
                total_code_hist[k_c] = total_code_hist.get(k_c, 0) + v_c

            write_linear_tp2(ckpt, writers, f"{p}.ffn.shared_experts.w1.weight", f"{p}.ffn.shared_experts.w1", "split_n")
            write_linear_tp2(ckpt, writers, f"{p}.ffn.shared_experts.w3.weight", f"{p}.ffn.shared_experts.w3", "split_n")
            write_linear_tp2(ckpt, writers, f"{p}.ffn.shared_experts.w2.weight", f"{p}.ffn.shared_experts.w2", "split_k")

            # Optional Engram projection
            if f"{p}.engram.wkv.weight" in ckpt.tensors:
                write_linear_tp2(ckpt, writers, f"{p}.engram.wkv.weight", f"{p}.engram.wkv", "split_k")
                write_exact_tensor(ckpt, writers, f"{p}.engram.q_weight", f"{p}.engram.q_weight|torch.float32", "float32")
                write_exact_tensor(ckpt, writers, f"{p}.engram.k_weight", f"{p}.engram.k_weight|torch.float32", "float32")

            # Evict old expert shards to keep virtual address space & page cache bounded (keep native+core shards 0..2)
            ckpt.evict_unused_shards({0, 1, 2})
            print(f"  layer {l:2d}/{n_layers - 1} done in {time.time() - tl:.2f}s (codes={hist})", flush=True)

        # 3. Copy DSpark MTP entries verbatim from existing rank caches
        for r, mr in mtp_readers.items():
            mtp_keys = [e[0] for e in mr.entries if e[0].startswith("mtp.")]
            print(f"[build_fitq2_cache] Copying {len(mtp_keys)} DSpark MTP entries into rank {r}...", flush=True)
            for key in mtp_keys:
                mr.copy_entry_to(key, writers[r])

    finally:
        ckpt.close()
        for mr in mtp_readers.values():
            mr.close()

    dt = time.time() - t0
    print(f"[build_fitq2_cache] DONE in {dt:.1f}s | total MoE code counts: {dict(sorted(total_code_hist.items()))}", flush=True)
    for r, w in writers.items():
        n_ent, sz = w.close()
        print(f"  rank {r}: {w.path} ({n_ent} entries, {sz / (1 << 30):.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
