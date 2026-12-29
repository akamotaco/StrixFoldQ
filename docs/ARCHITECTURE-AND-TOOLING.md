# Architecture, Launch Profiles & Operations Tooling (Pure FITQ 2.0)

Detailed reference for StrixFoldQ's **Pure FITQ 2.0 (`3.25 bpw`)** native AMD HIP kernel architecture (`202` kernels, `0` active Triton, `0` active FP8, `0` VGPR/scratch spills), 2-node launch profiles, and serving/operations tools.

---

## 1. Recommended Launch Profiles (2 × 128 GB Strix Halo)

DeepSeek-V4.1-Flash uses a compressed FP4 MLA KV cache (**`890 B/token`** in `POOL`) and a `636 MiB` GPU W8A8 ViT tower on `node0`. Two 128 GB boxes (`kho=off`, `1M` YaRN RoPE in `ds-kit`) run via [`tools/dsv41-hip/llm.sh`](../tools/dsv41-hip/llm.sh):

| Profile | Launch Command | `CONTEXT` / `POOL` | Concurrency | `MAX_IMAGE_TOKENS` *(window)* | `PROMPT_CACHE` | `LIMIT` / `RESERVE` | Typical Post-Init `NonCmaAvail` (`node0`/`node1`) | Best For |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| **`524k` (Pure FITQ 2.0 Default)** | `~/llm.sh start 524k --fitq2` (`--fitq2-unbound`) | `524,288` / `1,048,576` (`1M`) | `4` streams (`R=16`) | `32,768` *(up to `1,024` imgs)* | `1.0 GiB` (+ `64 GiB` NVMe) | `118G` / `3G` | **`5.9–6.0 GiB` / `5.3 GiB`** | Daily coding, Vision, & 4-stream agent workloads |
| **`1m` (Full Context)** | `~/llm.sh start 1m --fitq2` (`--fitq2-unbound`) | **`1,046,528`** (`~1M`) / **`2,097,152`** (`2M`) | `4` streams (`R=16`) | `32,768` *(up to `1,024` imgs)* | `0.5 GiB` (+ `64 GiB` NVMe) | `118G` / `3G` | **`~4.0+ GiB`** | Ultra-long single/dual sessions up to 1M context |

> **Multi-Window Vision Streaming, Cut-In & HTTP Body Limit**: Prompts exceeding the fixed `img_buf` window stream across chunks automatically with bounded encoder RAM (see [`docs/VISION-STREAMING-AND-PI-AGENT.md`](VISION-STREAMING-AND-PI-AGENT.md)). `llm.sh` enables interrupt-driven `FILL_CUT_IN=on` (`<= 8192` new tokens, `1000 ms` interleave slice) and `512 MiB` HTTP request body limit by default.

---

## 2. Pure FITQ 2.0 Native HIP Kernel Architecture (`cd1d20ba1`)

All active inference paths execute on **202 native gfx1151 HIP kernels across 13 `.hsaco` objects** (`0` VGPR spills, `0` scratch bytes, `0` active Triton launches, `0` FP8 weight kernels):

- **Pure `TP=2` FITQ 2.0 Mixed-Code Routed MoE** ([`fitq2_moe.hip`](../zig/kernels/hip/dsv41/fitq2_moe.hip), [`fitq_experts.zig`](../zig/src/families/dsv41/fitq_experts.zig)):
  - Supports all 10 Block-128 FITQ 2.0 codes (`fq0p75..fq4`) with per-expert 40 B `tf_ds_fq2_expert_desc` descriptors, FP32 `s_row`, and exact TP=2 sharding (`inter_local=1152`).
  - Zero-sync graph-capturable decode (`rot_in_route` + `gateup_dec` with fused mid rotation + `down_dec` + `combine` / `combine_add`) and INT8-WMMA prefill (`pre_route` + flat const-offset 12w/SIMD `gateup_pre` + optional `MOE_PREFILL_BF16=1` `down_pre_bf16` / `combine_bf16`).
  - Powers both Main 384-expert MoE (mixed `fq1p5..fq4`) and DSpark MTP 128-expert MoE (`100%` `fq2`, 2.00 bpw).
- **Pure FITQ 2.0 Block-128 Attention, Shared Expert, MTP & LM Head Linears** ([`fitq2_linear.hip`](../zig/kernels/hip/dsv41/fitq2_linear.hip), [`fitq_linear.zig`](../zig/src/families/dsv41/fitq_linear.zig)):
  - Native Block-128 codes (`fq3p5`, `fq4`, `fq5`, `fq5p5`, `fq6`, `plain8_b128`) with WHT-128 + A8 quantized activations and factored-centre epilogue.
  - Decode fusions: `rmsnorm_rot_q_b128` (`q_norm` + `wq_b`, `main_norm` + MTP `wkv`, final `norm` + `head`), `dec_*_bf16_rope`, `attn_merge_rope_rot_b128` → `woa_dec_{fq4,plain8}_rot_q_b128` → `wo_b` (eliminates BF16 round-trip & `rot_q_b128`), `dec_small2_{fq4,fq5,plain8}` + `unrot2_bf16` / `unrot_swiglu_rot_q_b128`, and `head_plain8_m32_f32`.
  - Prefill fusions: `BM=64/128/256` INT8-WMMA tiles (`pre128_*`, `pre256_fq6_f32`, `woa_pre{128,256}_*_rot_q_b128`, 3-in-1 `shared_swiglu_rot_q_pre128_fq4`, and `pre128_plain8_add_bf16` for Engram).
  - Compact BF16 dense fallback ([`dense.hip`](../zig/kernels/hip/dsv41/dense.hip), [`dense.zig`](../zig/src/families/dsv41/dense.zig)) retained solely for tiny BF16 compressor/indexer projections (`compressor.{wkv,wgate}`, `indexer.wk`).
- **100% Native HIP HyperConn, Attention, Indexer, Routing, RoPE & Markov** ([`aux_hc.hip`](../zig/kernels/hip/dsv41/aux_hc.hip), [`aux_attn.hip`](../zig/kernels/hip/dsv41/aux_attn.hip), [`aux_index.hip`](../zig/kernels/hip/dsv41/aux_index.hip), [`aux_gate.hip`](../zig/kernels/hip/dsv41/aux_gate.hip), [`aux_rope.hip`](../zig/kernels/hip/dsv41/aux_rope.hip), [`aux_markov.hip`](../zig/kernels/hip/dsv41/aux_markov.hip), [`aux.hip`](../zig/kernels/hip/dsv41/aux.hip), [`glue.hip`](../zig/kernels/hip/dsv41/glue.hip)):
  - Unified `hc_finish_c_body<RotMode>` & `hc_finish_dec_body<RotMode>` (parallel Sinkhorn + 1-pass collapse/RMSNorm + fused Block-128 `rot_q1`/`rot_q2`), `hc_mix_pf_c`, `hc_mix_dec`, `hc_post`, `hc_collapse`, `engram_gate`, `embed_init_int8row`.
  - 0-scratch `sparse_attn` + `sparse_attn_rot_b128` + `sparse_attn_merge`; 2-stage IU4 coarse-to-fine long-context indexer (`INDEX_APPROX=3`) + `topk_pruned_f32` / `topk_sel` / `topk_finish`.
  - Native `rowmm_parts`, `rowmm2`, `gate_logits`, `route`, `rope_heads`, `kv_norm_rope`, `rmsnorm_rope_fp4_store`, `rope_fp4qd_p2`, and full native Markov suite (`markov_{bias,score,finish,pick,race}`) + fused `glue.dspark_conf`.
- **Accelerated `int8row` / FP8 NVMe Engram AIO** ([`engram_io.zig`](../zig/src/families/dsv41/engram_io.zig), [`engram_aio.zig`](../zig/src/families/dsv41/engram_aio.zig), [`engram_cache.zig`](../zig/src/families/dsv41/engram_cache.zig), [`engram.zig`](../zig/src/families/dsv41/engram.zig)):
  - Zero-allocation ring-indexed Linux `io_submit` `O_DIRECT` AIO, drafter-hidden NVMe APST keep-awake, `mlock()`-pinned rank-local `ScalePin` (`732 MiB`/node) + L1-weighted 2-way LRU `RowCache` (`384/512 MiB`, OOM-guarded).
- **Zero-Overhead `WEIGHT_OVERRIDE` Sidecar & Linux 7.0 KHO OOM Guard** ([`rank_cache.zig`](../zig/src/families/dsv41/rank_cache.zig), [`weights.zig`](../zig/src/families/dsv41/weights.zig)):
  - Supports whole-tensor replacement and variable-offset byte-range sparse patching (`patch_offs`/`patch_lens`/`patch_data`) in-place during cache upload (`0 MiB` extra VRAM); subtracts `CmaFree` from `MemAvailable` across load/arena guards.

---

## 3. Serving & Operations Tooling (`tools/dsv41-hip/`, `relay/`, `tools/monitor/`)

| Tool | Purpose |
| --- | --- |
| [`build_fitq2_cache.py`](../tools/dsv41-hip/build_fitq2_cache.py) | Converts sharded FITQ 2.0 safetensors + Pure FITQ 2.0 MTP companion pack into TP=2 `rank{0,1}of2-fitq2-325.bin` (`108.09 GiB`/rank) and `engram_fitq.json` |
| [`quantize_mtp_fitq2.py`](../tools/dsv41-hip/quantize_mtp_fitq2.py) | Quantizes DSpark MTP routed experts (`fq2`) & linears (`fq4`) from lossless BF16 shards and repacks TFDSRK01 rank caches in-place (`repack`) |
| [`build_fitq2_unbound_sidecar.py`](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py) | Generates zero-overhead Pure FITQ 2.0 `3.25 bpw` Unbound v2 sidecars (`rank{0,1}of2-fitq2-325-unbound.bin`, `568` entries/rank) |
| [`extract_engram_rank.py`](../tools/dsv41-hip/extract_engram_rank.py) | Optional: extracts a 4K-aligned rank-local Engram slice (`92.27 GiB`) for zero 8K-split `O_DIRECT` reads |
| [`strixfold_https_proxy.py`](../tools/dsv41-hip/strixfold_https_proxy.py) | Zero-dependency dual-port API-Key streaming reverse proxy (LAN HTTP `:8080` + TLS 1.3 HTTPS `:8443` → `127.0.0.1:18080`) |
| [`relay/`](../relay/README.md) | Zero-dependency standalone HTTPS relay, OpenAI/Anthropic gateway & mobile-first PWA chat UI |
| [`tools/monitor/`](../tools/monitor/README.md) | Zero-dependency 5-tab real-time 2-node Web Monitoring Dashboard (`~/llm.sh dashboard start`, `:8899`) |
| [`llm.sh`](../tools/dsv41-hip/llm.sh) | Reboot-safe interactive 2-node launcher (`start [524k\|1m] [--fitq2\|--fitq2-unbound]`, auto-detects TCP vs RDMA & pairs `usb4_rdma*`, OOM/USB4/H2H/Linger checks — see [`SERVER-OPTIONS.md`](SERVER-OPTIONS.md)) |
| [`set_node0_ip.sh`](../tools/dsv41-hip/set_node0_ip.sh) | Switcher for `node0` IP (`wired` `10.42.0.1` ↔ LAN IP) without restarting the LLM |
| [`cluster_power.sh`](../tools/dsv41-hip/cluster_power.sh) | Safe dual-node simultaneous poweroff / reboot helper (`off\|reboot`) that flushes `sf-disk` first |
| [`tools/thermal/`](../tools/thermal/README.md) | **Beelink GTR9 Pro only** (hard-refuses other boards): dynamic `120W ↔ 140W` (`RyzenAdj`) & linear fan daemon |
| [`usb4_cable_test.sh`](../tools/dsv41-hip/usb4_cable_test.sh) | Dual-node USB4 40 Gbps cable validator (`20.0 Gb/s × 2` before/after bidirectional load & `0` lost frames) |
| [`tools/usb4-rdma/`](../tools/usb4-rdma/README.md) | Optional USB4-over-RDMA toolkit (`usb4_rdma_ctl.sh`, Linux 7.0 backports, `iommu-off`/`iommu-on`, TCP rollback) |
| [`pi_models.template.json`](../tools/dsv41-hip/pi_models.template.json) | Ready-to-use `pi agent` provider configuration (`64K` output, `524K` context, Vision + Reasoning) |
| [`searxng.sh`](../tools/dsv41-hip/searxng.sh) | Auto-updating rootless Podman/Docker SearXNG helper pinned to idle CPU cores with `1 GiB` RAM cap |
