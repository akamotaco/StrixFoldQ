#!/usr/bin/env python3
"""extract_fitq_vision.py: extract StrixFold vision sidecar + gate_bias_vl.safetensors
from either a Pure FITQ 2.0 checkpoint directory (`fitq_manifest.json` v2 + safetensors shards)
or a legacy FITQ 1.0 `model.fitq` file.

Usage:
    python3 tools/dsv41-hip/extract_fitq_vision.py \
        --model /path/to/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
        --vision-out /home/ubuntu/models/tf-port/fitq2-325/vision \
        --bias-out /home/ubuntu/tfp/ds-kit-1m/vision/gate_bias_vl.safetensors

Produces:
  1. VISION_OUT/{vision.safetensors, model.safetensors.index.json, SHA256SUMS}
     All 266 vision.*/aligner.*/image_* tensors in BF16 (135 exact BF16 byte-for-byte +
     131 int8row decoded via exact HalfToFloat(scale[r]) * (u8 - 128) -> IEEE RNE BF16).
  2. BIAS_OUT (gate_bias_vl.safetensors)
     All exact F32 *.ffn.gate.bias_vl tensors byte-for-byte (43 with MTP, or 40 main-only).
"""
import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
from pathlib import Path

import numpy as np

SHAPES = {
    "vision.patch_embed.proj.weight": [1024, 588],
    "vision.patch_embed.proj.bias": [1024],
    "vision.norm.weight": [1024],
    "aligner.w1.weight": [5120, 9216],
    "aligner.w1.bias": [5120],
    "aligner.w2.weight": [5120, 5120],
    "aligner.w2.bias": [5120],
    "image_start": [5120],
    "image_newline": [5120],
    "image_end": [5120],
}
BLOCK = {
    "norm1.weight": [1024],
    "norm2.weight": [1024],
    "attn.wqkv.weight": [3072, 1024],
    "attn.wqkv.bias": [3072],
    "attn.wo.weight": [1024, 1024],
    "attn.wo.bias": [1024],
    "mlp.w1.weight": [5632, 1024],
    "mlp.w2.weight": [1024, 2816],
}
for _i in range(32):
    for _k, _s in BLOCK.items():
        SHAPES[f"vision.blocks.{_i}.{_k}"] = _s
assert len(SHAPES) == 266


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    rounded = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype("<u2").tobytes()


def bf16_bytes_to_f32(raw: bytes | memoryview) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype("<u4") << np.uint32(16)).view("<f4")


class FitqSource:
    """Unified read-only adapter for FITQ 1.0 (`model.fitq`) and FITQ 2.0 (`fitq_manifest.json` v2)."""

    def __init__(self, path: str):
        p = Path(path)
        self.label = p.name
        self._v1_f = None
        self._v1_base = 0
        self._v2_dir = None
        self._v2_shards = {}
        self._v2_files = []

        if p.is_dir():
            mpath = p / "fitq_manifest.json"
            if not mpath.is_file():
                sys.exit(f"missing fitq_manifest.json in FITQ 2.0 directory: {p}")
            self._open_v2(mpath)
        elif p.name == "fitq_manifest.json":
            self._open_v2(p)
        else:
            self._open_v1(p)

    def _open_v1(self, p: Path):
        f = open(p, "rb")
        magic, ver, mlen = struct.unpack("<4sIQ", f.read(16))
        if magic != b"FITQ" or ver != 1:
            f.close()
            sys.exit(f"unexpected FITQ header: magic={magic!r}, ver={ver}")
        self._v1_f = f
        self._v1_base = 16 + mlen
        self.manifest = json.loads(f.read(mlen))
        self.tensors = self.manifest["tensors"]
        self.version = 1

    def _open_v2(self, mpath: Path):
        self._v2_dir = mpath.parent
        self.label = self._v2_dir.name
        with open(mpath, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        if self.manifest.get("format") != "FITQ" or self.manifest.get("version") != 2:
            sys.exit(
                f"unexpected FITQ v2 manifest: format={self.manifest.get('format')!r}, "
                f"version={self.manifest.get('version')!r}"
            )
        self.tensors = self.manifest["tensors"]
        self._v2_files = [self._v2_dir / s["file"] for s in self.manifest["meta"]["shards"]]
        self.version = 2

    def _shard_view(self, idx: int, st_name: str) -> memoryview:
        sh = self._v2_shards.get(idx)
        if sh is None:
            spath = self._v2_files[idx]
            f = open(spath, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hlen])
            sh = (f, mm, hdr, 8 + hlen)
            self._v2_shards[idx] = sh
        _, mm, hdr, base = sh
        lo, hi = hdr[st_name]["data_offsets"]
        return memoryview(mm)[base + lo : base + hi]

    def read_part(self, rec: dict, part_name: str) -> bytes | memoryview:
        if self.version == 1:
            off, nbytes = rec["parts"][part_name]
            self._v1_f.seek(self._v1_base + off)
            raw = self._v1_f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"truncated read for {part_name}: got {len(raw)}, expected {nbytes}")
            return raw
        return self._shard_view(int(rec["shard"]), rec["parts"][part_name])

    def close(self):
        if self._v1_f is not None:
            self._v1_f.close()
            self._v1_f = None
        for f, mm, _, _ in self._v2_shards.values():
            mm.close()
            f.close()
        self._v2_shards.clear()


def decode_int8row_to_bf16_chunks(src: FitqSource, rec: dict, name: str, row_chunk: int = 1024):
    shape = rec["shape"]
    if len(shape) != 2:
        raise ValueError(f"expected 2D int8row, got shape={shape}")
    r, k = shape
    scale_raw = src.read_part(rec, "scale")
    u8_raw = src.read_part(rec, "u8")
    if len(scale_raw) != r * 2 or len(u8_raw) != r * k:
        raise ValueError(f"bad part sizes for int8row {shape}: scale={len(scale_raw)}, u8={len(u8_raw)}")
    scale = np.frombuffer(scale_raw, dtype="<f2").reshape(r, 1).astype("<f4")
    if not np.isfinite(scale).all() or (scale < 0).any():
        raise ValueError(f"{name}: invalid int8row scale (min={float(scale.min())}, max={float(scale.max())})")
    u8 = np.frombuffer(u8_raw, dtype=np.uint8).reshape(r, k)
    for r0 in range(0, r, row_chunk):
        r1 = min(r, r0 + row_chunk)
        vals = scale[r0:r1] * (u8[r0:r1].astype(np.int16) - np.int16(128)).astype("<f4")
        if not np.isfinite(vals).all():
            raise ValueError(f"{name}: non-finite decoded BF16 values")
        yield f32_to_bf16_bytes(vals)


def identity(digests):
    h = hashlib.sha256()
    for name in sorted(digests):
        h.update(name.encode() + digests[name].encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        required=True,
        help="Path to FITQ 2.0 checkpoint directory (or fitq_manifest.json) or legacy FITQ 1.0 model.fitq",
    )
    ap.add_argument("--vision-out", required=True, help="Output directory for vision sidecar")
    ap.add_argument("--bias-out", required=True, help="Output path for gate_bias_vl.safetensors")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src = FitqSource(args.model)
    try:
        tensors = src.tensors

        # ---- 1. Vision sidecar (266 BF16 tensors) ----
        vis_names = sorted(k for k in tensors if k.startswith(("vision.", "aligner.", "image_")))
        if set(vis_names) != set(SHAPES):
            missing = sorted(set(SHAPES) - set(vis_names))
            extra = sorted(set(vis_names) - set(SHAPES))
            sys.exit(f"vision tensor mismatch: missing={missing[:4]}, extra={extra[:4]}")

        os.makedirs(args.vision_out, exist_ok=True)
        for fn in ("vision.safetensors", "model.safetensors.index.json", "SHA256SUMS"):
            p = os.path.join(args.vision_out, fn)
            if os.path.lexists(p) and not args.overwrite:
                sys.exit(f"refusing to overwrite {p} (pass --overwrite)")
        if os.path.lexists(args.bias_out) and not args.overwrite:
            sys.exit(f"refusing to overwrite {args.bias_out} (pass --overwrite)")

        hdr, off = {}, 0
        for k in vis_names:
            rec = tensors[k]
            if rec["shape"] != SHAPES[k]:
                sys.exit(f"{k}: shape {rec['shape']} != expected {SHAPES[k]}")
            nbytes = 2 * numel(SHAPES[k])
            hdr[k] = {"dtype": "BF16", "shape": SHAPES[k], "data_offsets": [off, off + nbytes]}
            off += nbytes
        hdr["__metadata__"] = {
            "format": "pt",
            "source": f"FITQ v{src.version} vision sidecar (135 exact BF16 + 131 int8row->BF16) from {src.label}",
        }
        js = json.dumps(hdr, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 8)

        vis_path = os.path.join(args.vision_out, "vision.safetensors")
        tmp = vis_path + ".part"
        whole = hashlib.sha256()
        digests = {}
        exact_cnt = int8_cnt = 0
        try:
            with open(tmp, "wb") as dst:
                for piece in (struct.pack("<Q", len(js)), js):
                    dst.write(piece)
                    whole.update(piece)
                for k in vis_names:
                    rec = tensors[k]
                    kind = rec["kind"]
                    expect_n = 2 * numel(SHAPES[k])
                    th = hashlib.sha256()
                    written = 0
                    if kind == "exact" and rec.get("dtype") == "BF16":
                        raw = src.read_part(rec, "data")
                        bf = bf16_bytes_to_f32(raw)
                        if not np.isfinite(bf).all() or float(np.abs(bf).max()) > 1e4:
                            sys.exit(f"{k}: suspicious exact BF16 values (max_abs={float(np.abs(bf).max())})")
                        dst.write(raw)
                        whole.update(raw)
                        th.update(raw)
                        written = len(raw)
                        exact_cnt += 1
                    elif kind == "int8row":
                        for ch in decode_int8row_to_bf16_chunks(src, rec, k):
                            dst.write(ch)
                            whole.update(ch)
                            th.update(ch)
                            written += len(ch)
                        int8_cnt += 1
                    else:
                        sys.exit(f"unsupported vision tensor kind for {k}: {rec}")
                    if written != expect_n:
                        sys.exit(f"{k}: decoded {written} bytes, expected {expect_n}")
                    digests[k] = th.hexdigest()
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, vis_path)
        except BaseException:
            if os.path.lexists(tmp):
                os.unlink(tmp)
            raise

        total_id = identity(digests)
        index = {
            "metadata": {"total_size": off, "tensor_identity": total_id},
            "weight_map": {k: "vision.safetensors" for k in vis_names},
        }
        index_bytes = (json.dumps(index, indent=1, sort_keys=True) + "\n").encode()
        idx_path = os.path.join(args.vision_out, "model.safetensors.index.json")
        idx_tmp = idx_path + ".part"
        with open(idx_tmp, "wb") as out_f:
            out_f.write(index_bytes)
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(idx_tmp, idx_path)
        sums = (
            f"{whole.hexdigest()}  vision.safetensors\n"
            f"{hashlib.sha256(index_bytes).hexdigest()}  model.safetensors.index.json\n"
        )
        sums_path = os.path.join(args.vision_out, "SHA256SUMS")
        sums_tmp = sums_path + ".part"
        with open(sums_tmp, "w") as out_f:
            out_f.write(sums)
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(sums_tmp, sums_path)

        # ---- 2. gate_bias_vl.safetensors (exact F32 *.ffn.gate.bias_vl) ----
        bvl_names = sorted(k for k in tensors if k.endswith(".ffn.gate.bias_vl"))
        if len(bvl_names) not in (40, 43):
            sys.exit(f"expected 40 or 43 *.ffn.gate.bias_vl tensors, got {len(bvl_names)}")
        b_data, b_hdr, b_off = [], {}, 0
        for k in bvl_names:
            rec = tensors[k]
            if rec.get("kind") != "exact" or rec.get("dtype") != "F32":
                sys.exit(f"{k}: expected exact F32, got {rec}")
            raw = bytes(src.read_part(rec, "data"))
            f32 = np.frombuffer(raw, dtype="<f4")
            if not np.isfinite(f32).all() or float(np.abs(f32).max()) > 1e3:
                sys.exit(f"{k}: suspicious F32 bias_vl values (max_abs={float(np.abs(f32).max())})")
            expect_n = 4 * numel(rec["shape"])
            if len(raw) != expect_n:
                sys.exit(f"{k}: got {len(raw)} bytes, expected {expect_n}")
            b_hdr[k] = {"dtype": "F32", "shape": rec["shape"], "data_offsets": [b_off, b_off + len(raw)]}
            b_data.append(raw)
            b_off += len(raw)
        b_hdr["__metadata__"] = {
            "source": f"FITQ v{src.version} exact F32 *.ffn.gate.bias_vl from {src.label}",
        }
        b_js = json.dumps(b_hdr).encode()
        b_js += b" " * (-len(b_js) % 8)
        b_blob = struct.pack("<Q", len(b_js)) + b_js + b"".join(b_data)
        os.makedirs(os.path.dirname(os.path.abspath(args.bias_out)), exist_ok=True)
        bias_tmp = args.bias_out + ".part"
        try:
            with open(bias_tmp, "wb") as out_f:
                out_f.write(b_blob)
                out_f.flush()
                os.fsync(out_f.fileno())
            os.replace(bias_tmp, args.bias_out)
        except BaseException:
            if os.path.lexists(bias_tmp):
                os.unlink(bias_tmp)
            raise
        bias_sha = hashlib.sha256(b_blob).hexdigest()

        print(json.dumps({
            "fitq_version": src.version,
            "vision_tensors": len(vis_names),
            "vision_exact_bf16": exact_cnt,
            "vision_int8row_decoded": int8_cnt,
            "vision_payload_mib": round(off / 1048576.0, 2),
            "vision_sha256": whole.hexdigest(),
            "vision_tensor_identity": total_id,
            "bias_tensors": len(bvl_names),
            "bias_bytes": len(b_blob),
            "bias_sha256": bias_sha,
        }, indent=2))
    finally:
        src.close()


if __name__ == "__main__":
    main()
