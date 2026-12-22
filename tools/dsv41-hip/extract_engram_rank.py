#!/usr/bin/env python3
"""Extract 4K-aligned rank-local FITQ int8row Engram weight & scale files from an unaligned container (model.fitq).

Eliminates 6.25% 8 KiB cross-page O_DIRECT reads when `base_w % 4096 != 0` while using half the disk space
(only the contiguous `[row_lo, row_hi)` slice owned by `--rank` in TP `--world`).

Uses `posix_fadvise(POSIX_FADV_DONTNEED)` while streaming so host page cache is not bloated during live serving,
then verifies exact byte-for-byte parity across boundary and random rows before atomically writing `engram_fitq.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for d in range(3, int(math.isqrt(n)) + 1, 2):
        if n % d == 0:
            return False
    return True


def compute_rank_row_spans(
    *,
    num_layers: int,
    engram_ngram: int,
    engram_heads: int,
    engram_vocab: int,
    rank: int,
    world: int,
    interleave: bool = False,
) -> list[tuple[list[tuple[int, int]], int]]:
    """Mirror zig/src/families/dsv41/engram.zig exactly. Returns [([(row_lo, row_hi), ...], total_rows)] per layer."""
    cols = (engram_ngram - 1) * engram_heads
    if cols % world != 0:
        raise ValueError(f"cols {cols} not divisible by world {world}")
    if interleave:
        if world != 2 or engram_ngram != 4 or engram_heads % 2 != 0:
            raise ValueError("--interleave requires world=2, engram_ngram=4, even engram_heads")
        h = engram_heads // 2
        col_spans = [(0, h), (2 * h, 3 * h), (4 * h, 5 * h)] if rank == 0 else [(h, 2 * h), (3 * h, 4 * h), (5 * h, 6 * h)]
    else:
        per = cols // world
        col_spans = [(rank * per, (rank + 1) * per)]
    seen: set[int] = set()
    out: list[tuple[list[tuple[int, int]], int]] = []
    for _ in range(num_layers):
        primes: list[int] = []
        for _o in range(engram_ngram - 1):
            cur = engram_vocab - 1
            for _h in range(engram_heads):
                while True:
                    cur += 1
                    if cur not in seen and is_prime(cur):
                        seen.add(cur)
                        primes.append(cur)
                        break
        offs = [0]
        for p in primes:
            offs.append(offs[-1] + p)
        out.append(([(offs[lo], offs[hi]) for lo, hi in col_spans], offs[-1]))
    return out


def stream_copy_spans(
    src_path: str,
    src_base: int,
    spans: list[tuple[int, int]],
    row_bytes: int,
    dst_path: pathlib.Path,
    label: str,
) -> list[int]:
    """Copy one or more row spans sequentially into `dst_path`, 4K-aligning each span's start offset; return base_offs."""
    chunk = 16 * 1024 * 1024
    align = 4096
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    t0 = time.monotonic()
    total_len = sum((hi - lo) * row_bytes for lo, hi in spans)
    in_fd = os.open(src_path, os.O_RDONLY)
    out_fd = -1
    base_offs: list[int] = []
    ok = False
    try:
        out_fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        out_pos = 0
        copied_total = 0
        adv_out = 0
        for sp_idx, (row_lo, row_hi) in enumerate(spans):
            pad = (-out_pos) % align
            if pad:
                zeros = b"\x00" * pad
                written = 0
                while written < pad:
                    n = os.write(out_fd, zeros[written:])
                    if n <= 0:
                        raise OSError(f"Short pad write to {tmp_path}")
                    written += n
                out_pos += pad
            base_offs.append(out_pos)
            src_off = src_base + row_lo * row_bytes
            length = (row_hi - row_lo) * row_bytes
            copied = 0
            adv_in = src_off
            while copied < length:
                want = min(chunk, length - copied)
                data = os.pread(in_fd, want, src_off + copied)
                if not data:
                    raise EOFError(f"Unexpected EOF reading {src_path} at {src_off + copied}")
                view = memoryview(data)
                written = 0
                while written < len(view):
                    n = os.write(out_fd, view[written:])
                    if n <= 0:
                        raise OSError(f"Short write to {tmp_path}")
                    written += n
                copied += len(data)
                copied_total += len(data)
                out_pos += len(data)
                if out_pos - adv_out >= 128 * 1024 * 1024:
                    os.posix_fadvise(in_fd, adv_in, src_off + copied - adv_in, os.POSIX_FADV_DONTNEED)
                    os.fdatasync(out_fd)
                    os.posix_fadvise(out_fd, adv_out, out_pos - adv_out, os.POSIX_FADV_DONTNEED)
                    adv_in = src_off + copied
                    adv_out = out_pos
                    dt = time.monotonic() - t0
                    pct = 100.0 * copied_total / max(1, total_len)
                    gbps = (copied_total / (1 << 30)) / max(0.001, dt)
                    if copied_total % (4 * 1024 * 1024 * 1024) < chunk:
                        print(f"  [{label} s{sp_idx}] {pct:5.1f}% ({copied_total/(1<<30):.1f}/{total_len/(1<<30):.1f} GiB, {gbps:.2f} GiB/s)", flush=True)
            os.posix_fadvise(in_fd, adv_in, src_off + length - adv_in, os.POSIX_FADV_DONTNEED)
        os.fdatasync(out_fd)
        os.posix_fadvise(out_fd, adv_out, out_pos - adv_out, os.POSIX_FADV_DONTNEED)
        ok = True
    finally:
        os.close(in_fd)
        if out_fd >= 0:
            os.close(out_fd)
        if not ok:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    os.replace(tmp_path, dst_path)
    dt = time.monotonic() - t0
    print(f"  [{label}] DONE {total_len/(1<<30):.3f} GiB in {dt:.1f}s ({(total_len/(1<<30))/max(0.001,dt):.2f} GiB/s)", flush=True)
    return base_offs


def verify_spans(
    src_path: str,
    src_base: int,
    dst_path: pathlib.Path,
    spans: list[tuple[int, int]],
    base_offs: list[int],
    row_bytes: int,
    n_samples: int = 128,
) -> None:
    rng = random.Random(20261219)
    in_fd = os.open(src_path, os.O_RDONLY)
    out_fd = os.open(str(dst_path), os.O_RDONLY)
    try:
        for (row_lo, row_hi), dst_base in zip(spans, base_offs):
            check_ids = [row_lo, row_lo + 1, row_lo + 15, row_lo + 16, (row_lo + row_hi) // 2, row_hi - 2, row_hi - 1]
            check_ids.extend(rng.randrange(row_lo, row_hi) for _ in range(n_samples))
            for r in check_ids:
                want = os.pread(in_fd, row_bytes, src_base + r * row_bytes)
                got = os.pread(out_fd, row_bytes, dst_base + (r - row_lo) * row_bytes)
                if want != got:
                    raise RuntimeError(f"Parity mismatch at row {r} in {dst_path}!")
    finally:
        os.close(in_fd)
        os.close(out_fd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract 4K-aligned rank-local Engram files")
    ap.add_argument("--engram-dir", required=True, help="Path containing engram_fitq.json")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--engram-ngram", type=int, default=4)
    ap.add_argument("--engram-heads", type=int, default=8)
    ap.add_argument("--engram-vocab", type=int, default=16000000)
    ap.add_argument("--interleave", action="store_true", help="OPT-6: extract 3 interleaved 4-head spans per layer")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    edir = pathlib.Path(args.engram_dir).resolve()
    manifest_path = edir / "engram_fitq.json"
    backup_path = edir / "engram_fitq.json.orig_model_fitq"
    src_manifest = json.loads((backup_path if backup_path.exists() else manifest_path).read_text())
    if src_manifest.get("format") != "int8row":
        raise SystemExit(f"Unsupported format: {src_manifest.get('format')}")

    layers_sorted = sorted((int(k), v) for k, v in src_manifest["layers"].items())
    layer_spans = compute_rank_row_spans(
        num_layers=len(layers_sorted),
        engram_ngram=args.engram_ngram,
        engram_heads=args.engram_heads,
        engram_vocab=args.engram_vocab,
        rank=args.rank,
        world=args.world,
        interleave=args.interleave,
    )

    total_need = 0
    plan = []
    for (layer_id, meta), (spans, total_rows) in zip(layers_sorted, layer_spans):
        if int(meta["rows"]) != total_rows:
            raise SystemExit(f"Layer {layer_id} rows mismatch: manifest={meta['rows']} computed={total_rows}")
        if int(meta.get("row_base", 0)) != 0 or meta.get("spans"):
            raise SystemExit(f"Source manifest already sliced")
        row_w, row_s = int(meta["row_w"]), int(meta["row_s"])
        cnt = sum(hi - lo for lo, hi in spans)
        w_bytes, s_bytes = cnt * row_w, cnt * row_s
        total_need += w_bytes + s_bytes
        plan.append((layer_id, meta, spans, total_rows, w_bytes, s_bytes))

    free_bytes = shutil.disk_usage(edir).free
    mode_tag = "interleaved" if args.interleave else "contiguous"
    print(f"Plan ({mode_tag}) for rank {args.rank}/{args.world} in {edir}: need {total_need/(1<<30):.2f} GiB, free {free_bytes/(1<<30):.2f} GiB")
    for layer_id, meta, spans, total_rows, w_bytes, s_bytes in plan:
        sp_str = ", ".join(f"[{lo:,}..{hi:,})" for lo, hi in spans)
        print(f"  layer {layer_id}: spans {sp_str} of {total_rows:,} -> w={w_bytes/(1<<30):.3f} GiB, s={s_bytes/(1<<20):.2f} MiB (src base_w%4096={int(meta['base_w'])%4096})")
    if free_bytes < total_need + (32 << 30):
        raise SystemExit(f"Insufficient disk headroom! Need {total_need/(1<<30):.1f} GiB + 32 GiB safety margin, only {free_bytes/(1<<30):.1f} GiB free.")
    if args.dry_run:
        return

    if not backup_path.exists():
        shutil.copy2(manifest_path, backup_path)
        print(f"Backed up original manifest to {backup_path}")

    new_layers = {}
    suffix = f"r{args.rank}_il" if args.interleave else f"r{args.rank}"
    for layer_id, meta, spans, total_rows, w_bytes, s_bytes in plan:
        row_w, row_s = int(meta["row_w"]), int(meta["row_s"])
        dst_w = edir / f"layer{layer_id}_{suffix}_u8.bin"
        dst_s = edir / f"layer{layer_id}_{suffix}_scale.bin"
        bw_offs = stream_copy_spans(meta["path_w"], int(meta["base_w"]), spans, row_w, dst_w, f"L{layer_id} weights")
        bs_offs = stream_copy_spans(meta["path_s"], int(meta["base_s"]), spans, row_s, dst_s, f"L{layer_id} scales")
        verify_spans(meta["path_w"], int(meta["base_w"]), dst_w, spans, bw_offs, row_w)
        verify_spans(meta["path_s"], int(meta["base_s"]), dst_s, spans, bs_offs, row_s)
        print(f"  [L{layer_id}] byte-for-byte parity verified across {len(spans)} span(s) OK", flush=True)
        entry = {
            "path_w": str(dst_w),
            "base_w": 0,
            "row_w": row_w,
            "path_s": str(dst_s),
            "base_s": 0,
            "row_s": row_s,
            "rows": total_rows if args.interleave else spans[0][1],
        }
        if args.interleave:
            entry["spans"] = [
                {"row_lo": lo, "row_hi": hi, "base_w": bw, "base_s": bs}
                for (lo, hi), bw, bs in zip(spans, bw_offs, bs_offs)
            ]
        else:
            entry["row_base"] = spans[0][0]
        new_layers[str(layer_id)] = entry

    new_manifest = {"format": "int8row", "layers": new_layers}
    tmp_manifest = edir / "engram_fitq.json.tmp"
    tmp_manifest.write_text(json.dumps(new_manifest, indent=2) + "\n")
    os.replace(tmp_manifest, manifest_path)
    print(f"Updated {manifest_path} atomically ({mode_tag}, 100% 4K aligned)!")


if __name__ == "__main__":
    main()
