#!/usr/bin/env python3
"""Merge a StrixFold FITQ 1.5 Pro Apex Stock TP=2 sidecar with:
  1) the 56 Unbound-v2-quantized FITQ 2.0.1 delta tensors (27x attn.wo_b + 29x ffn.shared_experts.w2), and
  2) the non-overlapping FITQ 1.0 Unbound v2 entries (29x ffn.gate.bias + 29x64 routed ffn.fitq.down_streams patches)
into a single unified TFDSRK01 sidecar (`rank{0,1}of2-fitq15-pro-apex-unbound.bin`).

Pure Python 3 stdlib (zero numpy/torch dependency) with bounded 16 MiB streaming I/O
and POSIX_FADV_DONTNEED hints so it can run safely alongside a live cluster without page-cache pressure.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

CHUNK = 16 * 1024 * 1024


def read_tfdsrk_index(path: Path) -> tuple[int, list[list]]:
    sz = path.stat().st_size
    if sz < 16:
        raise ValueError(f"{path}: file too small ({sz} B)")
    with open(path, "rb") as f:
        f.seek(sz - 16)
        data_end, magic = struct.unpack("<Q8s", f.read(16))
        if magic != b"TFDSRK01":
            raise ValueError(f"{path}: bad TFDSRK01 magic {magic!r}")
        if data_end > sz - 16:
            raise ValueError(f"{path}: invalid data_end={data_end} (size={sz})")
        f.seek(data_end)
        raw_idx = f.read(sz - 16 - data_end)
    idx = json.loads(raw_idx.decode("utf-8"))
    if not isinstance(idx, list):
        raise ValueError(f"{path}: index is not a JSON list")
    return data_end, idx


def fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def copy_range(src_f, src_off: int, nbytes: int, dst_f) -> None:
    src_f.seek(src_off)
    rem = nbytes
    done = 0
    while rem > 0:
        want = CHUNK if rem > CHUNK else rem
        buf = src_f.read(want)
        if len(buf) != want:
            raise EOFError(f"Short read at offset {src_off + done}: got {len(buf)}, want {want}")
        dst_f.write(buf)
        done += want
        rem -= want
    if nbytes >= CHUNK:
        fadvise_dontneed(src_f.fileno(), src_off, nbytes)


def read_exact(f, off: int, nbytes: int) -> bytes:
    f.seek(off)
    buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise EOFError(f"Short read at {off}: {len(buf)} != {nbytes}")
    return buf


def verify_output(path: Path, expect_entries: int) -> None:
    sz = path.stat().st_size
    data_end, idx = read_tfdsrk_index(path)
    if len(idx) != expect_entries:
        raise AssertionError(f"Entry count mismatch: {len(idx)} != {expect_entries}")
    seen: set[str] = set()
    cur = 0
    for row in idx:
        key, dtype, shape, off, nb = row
        if key in seen:
            raise AssertionError(f"Duplicate key: {key}")
        seen.add(key)
        if off != cur:
            raise AssertionError(f"Non-contiguous offset for {key}: {off} != {cur}")
        cur += nb
    if cur != data_end:
        raise AssertionError(f"Payload end {cur} != data_end {data_end}")
    print(f"[verify] OK: {path} ({len(idx)} entries, {sz / (1 << 30):.3f} GiB, contiguous, 0 dupes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge FITQ 1.5 Stock + Unbound 56 FITQ2 delta + Unbound v2 routed/gate patches.")
    ap.add_argument("--fitq15-stock", type=Path, required=True)
    ap.add_argument("--unbound-fitq15-delta", type=Path, required=True)
    ap.add_argument("--unbound-fitq10", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    _, stock_idx = read_tfdsrk_index(args.fitq15_stock)
    _, delta_idx = read_tfdsrk_index(args.unbound_fitq15_delta)
    _, ub10_idx = read_tfdsrk_index(args.unbound_fitq10)

    stock_map = {e[0]: e for e in stock_idx}
    delta_map = {e[0]: e for e in delta_idx}

    if len(delta_map) != len(delta_idx):
        raise ValueError("Duplicate keys in --unbound-fitq15-delta")
    if len(delta_idx) != 56 * 6:
        raise ValueError(f"Expected 336 entries (56 tensors x 6 parts) in delta, got {len(delta_idx)}")

    # Validate every delta key replaces a stock key with identical dtype, shape, and byte size
    for k, (_, dt, sh, _, nb) in delta_map.items():
        if k not in stock_map:
            raise ValueError(f"Delta key {k!r} not found in stock sidecar (rank mismatch?)")
        _, sdt, ssh, _, snb = stock_map[k]
        if (dt, sh, nb) != (sdt, ssh, snb):
            raise ValueError(f"Key {k!r} metadata mismatch: delta={(dt, sh, nb)} vs stock={(sdt, ssh, snb)}")

    # Partition unbound-v2 FITQ 1.0 entries: copy gate.bias + routed down_streams patches; skip replaced wo_b / sh_w2
    ub10_keep: list[list] = []
    cnt_gb = cnt_pids = cnt_pdata = cnt_skip_wob = cnt_skip_sh = 0
    for e in ub10_idx:
        k = e[0]
        if k.endswith(".ffn.gate.bias|torch.float32"):
            ub10_keep.append(e)
            cnt_gb += 1
        elif k.endswith(".ffn.fitq.down_streams|None|patch_ids"):
            ub10_keep.append(e)
            cnt_pids += 1
        elif k.endswith(".ffn.fitq.down_streams|None|patch_data"):
            ub10_keep.append(e)
            cnt_pdata += 1
        elif ".attn.wo_b|" in k and k.endswith("|fitq_streams"):
            cnt_skip_wob += 1
        elif ".ffn.shared_experts.w2|" in k and (k.endswith("|fp8_data") or k.endswith("|fp8_scales")):
            cnt_skip_sh += 1
        else:
            raise ValueError(f"Unexpected entry in --unbound-fitq10: {k!r}")

    if (cnt_gb, cnt_pids, cnt_pdata, cnt_skip_wob, cnt_skip_sh) != (29, 29, 29, 27, 58):
        raise ValueError(
            f"Unexpected unbound-v2 entry counts: gb={cnt_gb}, pids={cnt_pids}, pdata={cnt_pdata}, "
            f"skip_wob={cnt_skip_wob}, skip_sh={cnt_skip_sh}"
        )

    for e in ub10_keep:
        if e[0] in stock_map:
            raise ValueError(f"Key collision between stock FITQ 1.5 and unbound-v2 keep set: {e[0]!r}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_name(args.out.name + ".tmp")

    out_idx: list[list] = []
    pos = 0
    replaced_cnt = 0
    sign_checks = 0

    try:
        with (
            open(args.fitq15_stock, "rb") as f_stock,
            open(args.unbound_fitq15_delta, "rb") as f_delta,
            open(args.unbound_fitq10, "rb") as f_ub10,
            open(tmp_out, "wb") as f_out,
        ):
            # 1) Write all FITQ 1.5 entries (substituting the 56 Unbound-quantized tensors)
            for k, dt, sh, off, nb in stock_idx:
                if k in delta_map:
                    _, _, _, doff, dnb = delta_map[k]
                    if k.endswith("|fitq_sign_in") or k.endswith("|fitq_out_signs"):
                        b_stock = read_exact(f_stock, off, nb)
                        b_delta = read_exact(f_delta, doff, dnb)
                        if b_stock != b_delta:
                            raise AssertionError(f"Sign vector mismatch on {k!r}!")
                        sign_checks += 1
                    copy_range(f_delta, doff, dnb, f_out)
                    replaced_cnt += 1
                else:
                    copy_range(f_stock, off, nb, f_out)
                out_idx.append([k, dt, sh, pos, nb])
                pos += nb

            # 2) Append non-overlapping Unbound v2 entries (29 gate.bias + 29x2 down_streams patches)
            for k, dt, sh, off, nb in ub10_keep:
                copy_range(f_ub10, off, nb, f_out)
                out_idx.append([k, dt, sh, pos, nb])
                pos += nb

            # 3) Write TFDSRK01 footer
            ix_bytes = json.dumps(out_idx).encode("ascii")
            data_end = pos
            f_out.write(ix_bytes)
            f_out.write(struct.pack("<Q", data_end))
            f_out.write(b"TFDSRK01")
            f_out.flush()
            os.fsync(f_out.fileno())
            fadvise_dontneed(f_out.fileno(), 0, 0)

        os.replace(tmp_out, args.out)
    except BaseException:
        if tmp_out.exists():
            tmp_out.unlink()
        raise

    dt = time.time() - t0
    print(
        f"[merge] DONE in {dt:.1f}s: replaced={replaced_cnt} FITQ1.5 entries "
        f"(sign_vectors_bit_identical={sign_checks}/112), appended={len(ub10_keep)} Unbound entries, "
        f"total={len(out_idx)} entries",
        flush=True,
    )
    verify_output(args.out, len(stock_idx) + len(ub10_keep))


if __name__ == "__main__":
    main()
