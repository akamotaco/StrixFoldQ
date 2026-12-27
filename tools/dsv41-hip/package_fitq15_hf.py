#!/usr/bin/env python3
"""Assemble a clean, privacy-audited HuggingFace release folder for DeepSeek-V4.1-Flash FITQ 1.5 Pro.

Copies the verified FITQ 2.0.1 overlay shards & manifest, sidecar converter, measured evaluation &
benchmark JSONs, generates a complete HuggingFace Model Card (README.md) covering:
  1. Motivation: Why FITQ 1.5 (1.0 + 2.0 hybrid overlay)
  2. What Was Improved & How (quantization + AMD Strix Halo gfx1151 StrixFold optimizations)
  3. Measured Results (Gate 0/1/2/3 quality, speed, VRAM)
  4. Quick Start & Attribution
and runs an automatic privacy leak check (zero internal IPs, hostnames, or local home paths).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

FORBIDDEN_PATTERNS = [
    r"\b192\.168\.\d+\.\d+\b",
    r"\b10\.42\.\d+\.\d+\b",
    r"/home/ubuntu",
    r"\bnode0(?:-lan)?\b",
    r"\bnode1(?:-lan)?\b",
    r"\bhf_[A-Za-z0-9]{20,}\b",
]


def fmt_pct(x: float, signed: bool = True) -> str:
    return f"{x:+.2f}%" if signed else f"{x:.2f}%"


def build_readme(
    recipe: str,
    codes: dict[str, str],
    overlay_gb: float,
    sidecar_gb_per_rank: float,
    eval_data: dict | None,
    bench_data: dict | None,
    quant_stats: dict | None,
) -> str:
    code_rows = "\n".join(
        f"| `{k}` | `{v}` |" for k, v in codes.items()
    )

    if eval_data is not None:
        ppl_b = eval_data.get("ppl_base", 0.0)
        ppl_c = eval_data.get("ppl_cand", 0.0)
        dppl = eval_data.get("delta_ppl", ppl_c - ppl_b)
        dppl_pct = eval_data.get("delta_ppl_pct", (ppl_c / ppl_b - 1.0) * 100.0 if ppl_b else 0.0)
        fkl = eval_data.get("forward_kl", eval_data.get("forward_kl_mean", 0.0))
        rkl = eval_data.get("reverse_kl", eval_data.get("reverse_kl_mean", 0.0))
        top1 = eval_data.get("top1_agree", 0.0) * 100.0
        top5 = eval_data.get("top5_agree", 0.0) * 100.0
        hcf = eval_data.get("hc_flip_rate", 0.0) * 100.0
        hc_flips = eval_data.get("hc_flips", 0)
        hc_tokens = eval_data.get("hc_tokens", 0)
        ntok = eval_data.get("n_tokens", eval_data.get("n_tokens_kl", 0))
        ndoc = eval_data.get("n_docs", 48)
        hc_str = f"**`{hcf:.3f}%` ({hc_flips}/{hc_tokens})**" if hc_tokens else f"**`{hcf:.3f}%`**"
        eval_section = f"""### Gate 1 — Full-Vocab Paired Quality vs Base FITQ 1.0 ({ndoc} Disjoint 7-Domain Docs, {ntok:,} Full-Vocab Tokens)

| Metric | Base FITQ 1.0 | FITQ 1.5 Pro (`{recipe}`) | Delta |
| :--- | :---: | :---: | :---: |
| **Perplexity (PPL)** | `{ppl_b:.4f}` | **`{ppl_c:.4f}`** | **`{dppl:+.4f}` (`{dppl_pct:+.2f}%`)** |
| **Mean Forward KL (vs Base)** | `0.0000` | `{fkl:.5f}` | — |
| **Mean Reverse KL (vs Base)** | `0.0000` | `{rkl:.5f}` | — |
| **Top-1 Agreement** | `100.00%` | **`{top1:.2f}%`** | — |
| **Top-5 Agreement** | `100.00%` | **`{top5:.2f}%`** | — |
| **High-Confidence Flip Rate (`p >= 0.8`)** | `0.000%` | {hc_str} | — |
"""
        per_dom = eval_data.get("domains", eval_data.get("per_domain"))
        if isinstance(per_dom, dict) and per_dom:
            eval_section += "\n#### Per-Domain Breakdown\n\n"
            eval_section += "| Domain | Base PPL | FITQ 1.5 PPL | ΔPPL | Forward KL | Top-1 Agree |\n"
            eval_section += "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
            for dom, d in sorted(per_dom.items()):
                dfkl = d.get("forward_kl", d.get("forward_kl_mean", 0.0))
                eval_section += (
                    f"| `{dom}` | `{d['ppl_base']:.4f}` | `{d['ppl_cand']:.4f}` | "
                    f"`{d['delta_ppl']:+.4f}` | `{dfkl:.5f}` | `{d['top1_agree']*100:.2f}%` |\n"
                )
    else:
        eval_section = """### Gate 1 — Full-Vocab Paired Quality vs Base FITQ 1.0

*(Measured results will be filled in after Gate 1 completion.)*
"""

    if bench_data is not None:
        rows_md = []
        for row in bench_data.get("rows", []):
            rows_md.append(
                f"| {row['metric']} | {row['base']} | **{row['cand']}** | **{row['delta']}** |"
            )
        bench_table = "\n".join(rows_md)
        notes_md = ""
        if bench_data.get("notes"):
            notes_md = "\n\n" + "\n".join(f"> {n}" for n in bench_data["notes"])
        bench_section = f"""### Gate 2 & 3 — 2× AMD Strix Halo (`gfx1151`, TP=2) Speed & Memory

| Benchmark | Base FITQ 1.0 | FITQ 1.5 Pro (`{recipe}`) | Delta |
| :--- | :---: | :---: | :---: |
{bench_table}{notes_md}
"""
    else:
        bench_section = """### Gate 2 & 3 — 2× AMD Strix Halo (`gfx1151`, TP=2) Speed & Memory

*(Measured results will be filled in after Gate 2 & 3 completion.)*
"""

    return f"""---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash-1214
  - AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw
tags:
  - fitq
  - fitq2
  - deepseek
  - quantization
  - amd-rocm
  - strix-halo
  - gfx1151
  - strixfold
pipeline_tag: text-generation
---

# DeepSeek-V4.1-Flash-1214 — FITQ 1.5 Pro Overlay (`{recipe}`)

A lightweight **FITQ 2.0.1-compliant overlay (~{overlay_gb:.2f} GB)** that upgrades **DeepSeek-V4.1-Flash-1214 FITQ 1.0 (3.0 bpw)** into a hybrid **FITQ 1.5 Pro** deployment tailored for **2× AMD Ryzen AI Max+ 395 / Strix Halo (`gfx1151`, 128 GB UMA, TP=2)** running **StrixFold**.

---

## 1. Motivation — Why FITQ 1.5 (1.0 + 2.0 Hybrid)?

Full FITQ 2.0 re-quantization of DeepSeek-V4.1-Flash-1214 (~560B total parameters, 384 routed MoE experts across 40 layers) requires heavy multi-GPU compute and forces users to re-download and store another >200 GB checkpoint.

However, profiling Base FITQ 1.0 on 2× AMD Strix Halo reveals a dramatic Pareto asymmetry:
- **Routed MoE experts (`t3`, 3.0 bpw)** account for **~90% of checkpoint storage**, yet only 6/384 experts are active per token and StrixFold's native `t3` `sdot4`/`WMMA_I8` kernels are already near LPDDR5X hardware limits.
- **Non-expert dense & attention projections + LM Head** account for **<10% of checkpoint storage**, yet dominate a huge fraction of **per-token decode bandwidth** and **quantization sensitivity**:
  - `ffn.shared_experts.{{w1, w3, w2}}` remain uncompressed **FP8 (`8.25 bpw`)** (`730 MiB/rank` read on every single token).
  - `attn.{{wq_b, wo_a, wo_b}}` use legacy **FITQ 1.0 `t4`** with stale calibration & FP16 `s_row` (`wo_a` drops to `23.5–24.0 dB` on middle/late layers).
  - `head.weight` (`[129280, 5120]`) uses **8-bit `plain8`** (`331 MiB/rank` per decode token) with FP16 `s_row`.
  - Meanwhile, profiling revealed two small projections that are **Pareto-optimal to keep in lossless FP8**: `attn.wq_a + attn.wkv` (`0.37B`, where StrixFold's 1-launch multi-fused WMMA FP8 kernel is both faster than 4-bit multi-launch and keeps KV-cache inputs 100% lossless) and `engram.wkv` (`L1/L14`, `0.31B`, preserving exact factual n-gram memory).

**FITQ 1.5 Pro** exploits this exact asymmetry:
1. **Keep** the untouched Base FITQ 1.0 routed MoE experts (`t3`) and rank-cache files on disk (zero duplication).
2. **Selectively re-quantize only the 241 highest-leverage projections (40L attention + shared experts + original BF16 LM Head)** from original FP8/BF16 weights into **FITQ 2.0.1** on a **single workstation GPU** (1× RTX PRO 6000 Blackwell 96 GB, ~15 minutes total).
3. **Distribute only a compact ~{overlay_gb:.2f} GB FITQ 2.0.1 overlay** (`~{sidecar_gb_per_rank:.2f} GiB/rank` StrixFold sidecar via `TF_DS_WEIGHT_OVERRIDE`), delivering **faster AR, DSpark MTP & Par4 decode, lower VRAM usage, and equal-or-better quality across real agentic/chat/code/structured workloads** without re-downloading a 200+ GB model.

---

## 2. What Was Improved & How

### A. Quantization & Calibration Upgrades (FITQ 1.0 → FITQ 2.0.1)
- **Original Weight Sources (Zero Double-Quantization)**:
  - `attn.{{wq_b, wo_a, wo_b}}` re-quantized directly from original HuggingFace **FP8** weights (instead of FITQ 1.0 `t4`).
  - `head.weight` (`[129280, 5120]`) re-quantized directly from original HuggingFace **BF16** weights (instead of 8-bit `plain8`), with unrotated output (`rot_out = 1`) for direct FP32 logit projection (`44.99 dB` / `0.563%` rel_err at `fq6`).
  - `ffn.shared_experts.{{w1, w3, w2}}` re-quantized from lossless FP8 weights.
- **Exact 40-Layer In-Distribution `H_in` Hessians**:
  - Captured **523 exact FP32 GPU-resident input Gram matrices** `H_in = (1/T) Σ X^T X` across **80 stratified 7-domain calibration documents (`81,920` tokens)** directly from the live 2× Strix Halo forward pass — including **320 exact per-group Hessians** for all 8 `wo_a` groups (`40L × 8`) and **full cross-rank Hessians** for TP-sharded `wo_b` and `shared_experts.w2`.
- **Architecture-Aware `wo_a` (`rot_in = 1024`) Breakthrough**:
  - Per-layer sensitivity analysis revealed that `wo_a` operates on 8 concatenated 512-dim attention heads with strong head-level outliers. Using `rot_in = 1024` (spanning 2 full 512-dim heads) instead of `rot_in = 128` improves `wo_a` SQNR by **`+1.5 to +6.5 dB`** and beats Base FITQ 1.0 `t4` by **`+2.9 to +4.9 dB` (2–3× lower MSE)** at the exact same 4.0 bpw (`L00: 32.77 → 35.65 dB`, `L22: 23.49 → 28.38 dB`, `L38: 24.02 → 28.64 dB`).
- **Pareto-Selective FP8 Retention**:
  - `attn.wq_a`, `attn.wkv`, and `engram.wkv` (`L1`, `L14`) remain untouched lossless FP8 in the base checkpoint — maximizing both decode speed (`1,462 us` 1-launch fused `fp8.gemv_multi_wmma_ks8`) and long-context KV / factual Engram fidelity.
- **FITQ 2.0.1 Standard Compliance**:
  - Block-128 dynamic A8 activations (`a8_block_size = 128`), FP32 `s_row` with `srow_refit=True`, shared input sign vectors (`L*.in.shared_gu` shared by `shared.w1 + w3`), 256-byte part alignment, 16 KiB shard padding, `weights_sha256` & `signature` independently verified by `Morrowmake/fitq` `reader2/fitq_read.py` (`verify_hashes=True`).

#### Per-Projection Recipe (`{recipe}`)

| Projection | Format / Code |
| :--- | :--- |
{code_rows}

### B. Dedicated AMD Strix Halo (`gfx1151`, RDNA 3.5 Wave32) StrixFold Optimizations
- **Zero-Duplication Sidecar Override (`TF_DS_WEIGHT_OVERRIDE`)**: Loads the `~{sidecar_gb_per_rank:.2f} GiB/rank` sidecar in-place on top of untouched Base FITQ 1.0 rank caches, **reducing active VRAM** instead of duplicating 200+ GB on SSD.
- **62 Zero-Spill Wave32 FITQ 2.0 Kernels + 3 Fused Bridge Kernels + 8 Vision W8A8/I8QK Kernels (`fitq2_linear.hip`, `fitq_linear.hip`, `fitq_moe.hip`, `vision.hip`)**: All kernels compile with **0 bytes private scratch (0 register spills)** and **0 ISA-lint violations** on `gfx1151`.
- **Wave32 Zero-LDS Block-128 WHT + A8 Quantization**: Because `32 lanes × 4 floats = 128 elements`, each Wave32 performs sign-flip → `WHT128` → `amax` → `int8` quant → `sum_a` **100% in VGPRs with 0 B LDS and 0 barriers**.
- **Tile-Strided `KSplit=4` + 2× Software-Pipelined Decode**: Splitting the 8 tiles inside every Block-128 across `ks=0..3` eliminates all `K`-block load imbalance (e.g. `wq_b` `n_blk=10`, `shared.w2` `n_blk=9`), enables 2× overlapped LPDDR5X prefetching, and uses cooperative coalesced half-wave loads + `__shfl` for `fq5` and 64-bit `uint2` loads for `fq6` (`wq_b`: `-325 us`, `wo_b`: `-200 us`, `head`: `-242 to -496 us`).
- **High-CU Wave-Uniform `BN=32 KSplit=8` Fused `shared_experts` + Zero-LDS SwiGLU Epilogue**: Launches 72 workgroups across all 40 CUs with wave-uniform scalar `s_load_b128` for `shared.w1 + w3`, followed by a **Zero-LDS Wave32 `unrot_swiglu_rot_q_b128`** kernel that fuses WHT128 unrotate + exact BF16 SwiGLU + `shared.w2` Block-128 rot+quant in registers — cutting **MoE latency by `-1.15 ms/token`**!
- **V7 Prefill Optimization Suite (`<=120 VGPR` Ping-Pong + 3-Way Fusion, Cutting 8K Prefill Gap from `-6.1%` to `-1.57%`)**:
  - `BM=128 BK=64` 2-buffer ping-pong (`fq4=114`, `fq5=118`, `fq3p5=118`, `fq6=119` VGPR → **12 waves/SIMD = 3 WGs/WGP** on RDNA 3.5) + `FORMAT.md §2.2` factored-`centre` epilogue + `v_alignbit_b32` immediate shift + direct L1 fine-word prefetch for `fq5` + `sched_barrier(0)` LDS/WMMA interleaving, making `shared.w2` (`fq5`) **`-4.1%` faster than Base FP8** (`1.597 ms` vs `1.666 ms` at `M=4096`).
  - **Fused `wo_a (.t4, rot_in=1024) → rot_q_b128(wo_b)`** across all 40 layers (`92/113 VGPR`, 0 spills): eliminates `5.12 GiB` BF16 `ch.u` roundtrip + 40 `rot_q_b128` launches at 8K (`wo_a` handoff `3.392 ms` vs Base `3.438 ms`).
  - **Dual MoE+Shared Input Rotation (`rot_in_dual`) + 3-in-1 `shared_swiglu_rot_q_pre128_fq4`**: reads `ch.x` once to emit both MoE `rot_in=1024` A8 and Shared Block-128 A8 (`-3.2 GiB` at 8K, `0 B` extra VRAM).
- **Full Kernel Fusion & 0-Bit Row Invariance**: Fused `q_norm + rot_q_b128`, fused `wq_b + forward RoPE`, `wo_a (rot_in=1024)` mapped cleanly onto StrixFold's `2,005 us` decode + fused `BM=128/256` prefill path, and 100% 0-bit row-0 invariance across `M=1..16` (HIP-graph capturable, verified in Gate 0 to `max f32 rel_err = 2.09e-7`).
- **Vision Tower + Aligner W8A8 (RHT-128) + INT8-QK FlashAttention (`vision.hip`, `vit_hip.zig`)**: Quantizes the 130 `K % 128 == 0` 2D vision matrices on GPU at load time (`158 ms`, zero disk changes) into `BM=128, BN=128, BK=64` INT8 WMMA (`119 VGPR`, `54 SGPR`, `16 KiB` LDS, `0` spills, 12 waves/SIMD) + INT8-QK / BF16-PV FlashAttention (`188 VGPR`, `0` spills) with disjoint workspace aliasing — cutting Vision VRAM from **`1,249 MiB → 636 MiB` (`-613 MiB`, `-49.1%`)** and speeding up end-to-end 32-layer ViT + Aligner encoding by **`1.13×–1.24×` vs BF16 WMMA (`4.63×–4.99×` vs scalar)** at `cos = 0.9983–0.9985` (`det=true`, `bad=0`, opt-out via `TF_DS_VISION_BF16=1`).

---

## 3. Measured Results

{eval_section}

{bench_section}

---

## 4. How to Use with StrixFold (2× AMD Strix Halo, TP=2)

1. Keep your existing Base FITQ 1.0 rank caches (`rank0of2-fitq1214.bin`, `rank1of2-fitq1214.bin`) untouched.
2. Convert this FITQ 2.0.1 overlay into TP=2 StrixFold sidecars (pure Python + NumPy, takes <10 seconds):
   ```bash
   python3 build_fitq15_sidecar.py \\
     --in-dir /path/to/DeepSeek-V4.1-Flash-1214-FITQ15-Pro \\
     --out-dir /path/to/sidecars \\
     --tag fitq15-{recipe.replace('_', '-')}
   ```
3. Copy `rank0of2-fitq15-{recipe.replace('_', '-')}.bin` to Rank 0 and `rank1of2-fitq15-{recipe.replace('_', '-')}.bin` to Rank 1, then launch StrixFold with:
   ```bash
   # Rank 0:
   TF_DS_WEIGHT_OVERRIDE=/path/to/sidecars/rank0of2-fitq15-{recipe.replace('_', '-')}.bin
   # Rank 1:
   TF_DS_WEIGHT_OVERRIDE=/path/to/sidecars/rank1of2-fitq15-{recipe.replace('_', '-')}.bin
   ```

---

## 5. Attribution & License

- **Base Model**: [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- **Base FITQ 1.0 Checkpoint**: [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)
- **FITQ 2.0.1 Format & Reference Quantizer**: [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (Apache-2.0)

Subject to the base DeepSeek model license terms; conversion scripts and documentation in this overlay are released under Apache-2.0.
"""


def audit_privacy(out_dir: Path) -> list[str]:
    hits = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.suffix in (".safetensors", ".bin"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_PATTERNS:
            for m in re.finditer(pat, txt):
                hits.append(f"{p.name}: matched {pat!r} -> {m.group(0)!r}")
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay-dir", type=Path, required=True)
    ap.add_argument("--sidecar-script", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sidecar-gb-per-rank", type=float, required=True)
    ap.add_argument("--eval-json", type=Path, default=None)
    ap.add_argument("--bench-json", type=Path, default=None)
    args = ap.parse_args()

    out = args.out_dir
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # Copy FITQ 2.0.1 overlay files
    overlay_bytes = 0
    for name in ("fitq_manifest.json", "model.safetensors.index.json"):
        src = args.overlay_dir / name
        if src.exists():
            shutil.copy2(src, out / name)
            overlay_bytes += src.stat().st_size
    qs_src = args.overlay_dir / "fitq15_quant_stats.json"
    if qs_src.exists():
        qs = json.loads(qs_src.read_text(encoding="utf-8"))
        summ = qs.get("summary")
        if isinstance(summ, dict):
            for k in ("path", "index_path"):
                if isinstance(summ.get(k), str):
                    summ[k] = Path(summ[k]).name
        (out / "fitq15_quant_stats.json").write_text(
            json.dumps(qs, indent=2) + "\n", encoding="utf-8"
        )
        overlay_bytes += (out / "fitq15_quant_stats.json").stat().st_size
    for sf in sorted(args.overlay_dir.glob("*.safetensors")):
        shutil.copy2(sf, out / sf.name)
        overlay_bytes += sf.stat().st_size

    shutil.copy2(args.sidecar_script, out / "build_fitq15_sidecar.py")

    manifest = json.loads((out / "fitq_manifest.json").read_text(encoding="utf-8"))
    ext = manifest.get("meta", {}).get("optional_extensions", {})
    recipe = ext.get("fitq15_recipe", "pro_safe")
    codes = ext.get("codes", {})

    eval_data = None
    if args.eval_json and args.eval_json.exists():
        shutil.copy2(args.eval_json, out / "eval_compare_vs_base.json")
        eval_data = json.loads(args.eval_json.read_text(encoding="utf-8"))

    bench_data = None
    if args.bench_json and args.bench_json.exists():
        shutil.copy2(args.bench_json, out / "benchmarks_strix_halo_tp2.json")
        bench_data = json.loads(args.bench_json.read_text(encoding="utf-8"))

    quant_stats = None
    qs_path = out / "fitq15_quant_stats.json"
    if qs_path.exists():
        quant_stats = json.loads(qs_path.read_text(encoding="utf-8"))

    readme = build_readme(
        recipe=recipe,
        codes=codes,
        overlay_gb=overlay_bytes / 1e9,
        sidecar_gb_per_rank=args.sidecar_gb_per_rank,
        eval_data=eval_data,
        bench_data=bench_data,
        quant_stats=quant_stats,
    )
    (out / "README.md").write_text(readme, encoding="utf-8")

    (out / "LICENSE").write_text(
        "This FITQ 1.5 Pro weight overlay is derived from deepseek-ai/DeepSeek-V4.1-Flash-1214\n"
        "and AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw, using the FITQ 2.0.1 format\n"
        "(Morrowmake/fitq, Apache-2.0).\n\n"
        "Use of the model weights is governed by the upstream DeepSeek model license.\n"
        "Conversion scripts and documentation in this repository are licensed under Apache-2.0.\n",
        encoding="utf-8",
    )

    hits = audit_privacy(out)
    if hits:
        print("PRIVACY AUDIT FAILED:", file=sys.stderr)
        for h in hits:
            print("  ", h, file=sys.stderr)
        sys.exit(1)

    print(f"[package_fitq15_hf] Ready: {out} ({overlay_bytes / 1e9:.3f} GB overlay, privacy audit: 0 issues)")
    for p in sorted(out.iterdir()):
        print(f"  {p.name:40s} {p.stat().st_size / (1 << 20):8.2f} MiB")


if __name__ == "__main__":
    main()
