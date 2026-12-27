# Architecture, Launch Profiles & Operations Tooling

Detailed reference for StrixFold's FITQ HIP kernel architecture, 2-node launch profiles, and serving/operations tools.

---

## 1. Recommended Launch Profiles (2 × 128 GB Strix Halo)

DeepSeek-V4.1-Flash uses a compressed FP4 MLA KV cache (**`890 B/token`** in `POOL`) and a fixed-size ViT tower (`1,249 MiB` on `node0`, `img_buf` only `10 KiB/image token` per rank). Two 128 GB boxes (`kho=off`, `1M` YaRN RoPE in `ds-kit`) support three ready-made profiles via [`tools/dsv41-hip/llm.sh`](../tools/dsv41-hip/llm.sh):

| Profile | Launch Command | `CONTEXT` / `POOL` | Concurrency | `MAX_IMAGE_TOKENS` *(window)* | `PROMPT_CACHE` | `LIMIT` / `RESERVE` | Est. `node0` Free RAM (cache full) | Best For |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | --- |
| **`524k`** *(Default)* | `~/llm.sh start 524k [--unbound]` | `524,288` / `1,048,576` (`1M`) | `4` streams (`R=16`) | `131,072` *(up to `1,024` imgs)* | `0.5 GiB` | `111G` / `7G` | **`~7.5 GiB`** (`~7.0G`) | Daily coding & agent use with maximum OS headroom |
| **`1m`** *(Full Spec)* | `~/llm.sh start 1m [--unbound]` | **`1,046,528`** (`~1M`) / **`2,097,152`** (`2M`) | `4` streams (`R=16`) | **`131,072`** *(up to `1,024` imgs)* | `0.5 GiB` | `113G` / `6G` | **`~6.5 GiB`** (`~6.0G`) | 1–2 ultra-long sessions (up to full 1M context each) + heavy Vision |
| **`wide`** *(3–4 Users)* | `~/llm.sh start wide [--unbound]` | `524,288` / **`2,097,152`** (`2M`) | `4` streams (`R=16`) | **`131,072`** *(up to `1,024` imgs)* | **`1.0 GiB`** | `113G` / `6G` | **`~7.0 GiB`** (`~6.0G`) | 3–4 concurrent users (`4 × 512K` contention-free KV pool + 2× GPU prefix cache) |

> **Why `MEMORY_LIMIT_GB` & `MEMORY_RESERVE_GIB` change in `1m`/`wide`**: On `node0` (which also hosts the `1.22 GiB` ViT tower), raising `MEMORY_LIMIT_GB` to `113` prevents HIP admission refusal, and lowering `MEMORY_RESERVE_GIB` from `8` → `6` ensures the Engram OOM guard (`NonCmaAvail - (reserve + 1.5 GiB ViT margin)`) preserves 100% of `ENGRAM_PIN_SCALES` (`732 MiB`) and `ENGRAM_ROW_CACHE_MIB` (`512 MiB` rank 0 / `768 MiB` rank 1). Keeping `ROUND_ROWS=16` (`4` streams) stays inside the `R<=16` kernel sweet spot.
>
> **Multi-Window Vision Streaming, Cut-In & HTTP Body Limit**: `MAX_IMAGE_TOKENS=131072` sets the fixed `1,280 MiB/rank` `img_buf` streaming window — prompts exceeding `128K` cumulative image tokens stream across chunks automatically with bounded encoder RAM (see [`docs/VISION-STREAMING-AND-PI-AGENT.md`](VISION-STREAMING-AND-PI-AGENT.md)). `llm.sh` enables interrupt-driven `FILL_CUT_IN=on` by default (`<= 8192` new tokens, `1000 ms` interleave slice — `0%` overhead when solo, `~1.5 s` TTFT for short requests during long prefills) and defaults the HTTP request body cap to `512 MiB` (`--body-mib=32|128|512`, `--cut-in=on|off`).

---

## 2. Key FITQ Architecture Features (Post-9D Wave 1 + Wave 2)

- **Pure `TP=2` FITQ `t3` Routed MoE** ([`fitq_moe.hip`](../zig/kernels/hip/dsv41/fitq_moe.hip), [`fitq_experts.zig`](../zig/src/families/dsv41/fitq_experts.zig)): All 384 experts split across intermediate dim (`inter_local=1152`) with `addrspace(1)` `DirectB64` decode (`MaxGroup=8`, `KSplit=4`, `0` spills), Adaptive WideBK (`BK=64/48/32/24/16`) 2× pipelined prefill saturating ~85–95% of LPDDR5X bandwidth (`190–200 GB/s`), and unrolled `top_k==6` MLP + prefill NT-streaming `tf_ds_fitq_combine` (`228 GB/s`, `28 VGPR`, `0` spills, `0` flat).
- **FP16-Trick 32-Bank XOR FP8 GEMM, Coalesced `KSplit` WMMA Decode & Hybrid Q4_0 Drafter** ([`fp8.hip`](../zig/kernels/hip/dsv41/fp8.hip), [`dense.zig`](../zig/src/families/dsv41/dense.zig)):
  - Branchless IEEE FP16 identity `E4M3fn(b)·2^(sc-127) == FP16(map(b))·2^(sc-119)` (`tf_ds_fp8_u2_to_bf16_u4`, 0-bit exact across all 254 finite bytes) accelerates both prefill GEMMs and `KSplit` WMMA decode (`ks4`/`ks8`/`multi`/`shared_swiglu`, 100% row-invariant).
  - 32-bank conflict-free XOR LDS (`32,768 B` exact on `128×128` → `2 WGs/CU` with `2×4` waves = `256t`, `0.75` LDS loads/WMMA, `168 VGPR`, `0` spills; `16,384 B` on `64×64`): **`+11.5% ~ +27.5%`** across all DSV41 FP8 projections (weighted avg **`+17.5%`**).
  - Hybrid `BN=16/MaxGroup=16` Q4_0 DSpark MTP drafter (zero-LDS scalar for `rr<=2` + coalesced `KSplit` LDS-WMMA for `rr=3..16`, `0` spills).
- **Native FITQ `t4` Attention & `plain8` LM Head** ([`fitq_linear.hip`](../zig/kernels/hip/dsv41/fitq_linear.hip), [`fitq_linear.zig`](../zig/src/families/dsv41/fitq_linear.zig)):
  - Rotated-space WHT + A8 execution with fused `rmsnorm_rot_q_256` (`q_norm` + `wq_b` rot/quant), `attn_merge_rope_rot1024` (fused split-merge + inv-RoPE + `rot_q_1024`), and `dec_t4_bf16_rope`.
  - Large-prefill **`BM=256, BN=128, BK=64`** (`pre_t4_256_*` / `woa_pre_t4_256_bf16`, `512t`, 1 tile decoded/half-wave → 2× less quarter-rate `v_mul_lo_u32` decode & weight traffic, `112 VGPR`, `32 KiB` LDS, **`37.4–38.2 TOPS`**, `+1.8% ~ +10.1%`), software-pipelined `BM=128` (`91 VGPR`, `16 wv/SIMD`) for medium prefills, `s_load_b128` 1-pass `R=1..16` decode (`168–198 GB/s`), and LDS `WCols=4` pure-FP32 `plain8` LM head (`232 GB/s`).
- **Native HIP Routing, HyperConn & Long-Context Indexer/Attention** ([`aux_gate.hip`](../zig/kernels/hip/dsv41/aux_gate.hip), [`aux_hc.hip`](../zig/kernels/hip/dsv41/aux_hc.hip), [`aux_index.hip`](../zig/kernels/hip/dsv41/aux_index.hip), [`aux_attn.hip`](../zig/kernels/hip/dsv41/aux_attn.hip), [`aux.hip`](../zig/kernels/hip/dsv41/aux.hip)):
  - `aux.index_rows_kt` (`fp4x4_lut`, `217 VGPR` → `6 waves/SIMD`, NT store, `45 TFLOP/s` = `85.5%` silicon peak) & `aux.index_rows_pooled` (`210 VGPR`).
  - Single-kernel fused **`aux.topk_pruned`** (`3.35×` faster end-to-end, eliminates `35–109 MiB` `cand` DRAM round-trips) + 12-bit Pass-0 `aux.topk_i64`.
  - Native **`aux.engram_gate`** (`76 VGPR`, `rows>256` NT, `1.14–1.31×`), **`aux.hc_mix_pf`** (`1.78×`), `aux.hc_mix_dec`, `aux.hc_finish`, `aux.rowmm_parts`, `aux.route`, 0-scratch `aux.sparse_attn` (`220 VGPR`), and vectorized `glue.gather_rows` (`1.78×`).
- **Accelerated `int8row` Engram AIO** ([`engram_io.zig`](../zig/src/families/dsv41/engram_io.zig), [`engram_aio.zig`](../zig/src/families/dsv41/engram_aio.zig), [`engram_cache.zig`](../zig/src/families/dsv41/engram_cache.zig), [`engram.zig`](../zig/src/families/dsv41/engram.zig)):
  - Zero-allocation ring-indexed Linux `io_submit` `O_DIRECT` AIO with L1/L14 split submission, rank-halved hashing (`hashesRange`/`hashesCols`), drafter-hidden NVMe APST keep-awake, rank-local `ScalePin` (`732 MiB`/node), rank-asymmetric bounded 2-way LRU `RowCache` (`R0=256 MiB / R1=1536 MiB`, OOM-guarded), optional 4K-aligned rank-sliced table extraction (`extract_engram_rank.py`), and opt-in **`TF_DS_ENGRAM_SHARD=interleaved`** (`4/4/4` 2/3/4-gram head symmetry via one-time `25.8 MiB` startup RDMA swap, 0-bit exact).
- **Zero-Overhead `WEIGHT_OVERRIDE` Sidecar & Linux 7.0 KHO OOM Guard** ([`rank_cache.zig`](../zig/src/families/dsv41/rank_cache.zig), [`weights.zig`](../zig/src/families/dsv41/weights.zig)): Overwrites whole tensors and sparse expert slices directly on upload with SHA-256 verification and `sf-disk` namespace isolation; subtracts `CmaFree` from `MemAvailable` across load/arena guards.

---

## 3. Serving & Operations Tooling (`tools/dsv41-hip/`, `relay/`, `tools/monitor/`)

| Tool | Purpose |
| --- | --- |
| [`prepare_fitq_inputs.cpp`](../tools/dsv41-hip/prepare_fitq_inputs.cpp) | Converts `model.fitq` into TP2 `rank0`/`rank1` caches (`100.4 GiB`/rank), `engram_fitq.json`, and FP8 DSpark weights |
| [`extract_engram_rank.py`](../tools/dsv41-hip/extract_engram_rank.py) | Extracts a 4K-aligned rank-local Engram slice (`92.27 GiB`, contiguous or `--interleave` 3-span) for zero 8K-split `O_DIRECT` reads |
| [`extract_fitq_vision.py`](../tools/dsv41-hip/extract_fitq_vision.py) | Extracts HIP ViT vision sidecar (`SHA256SUMS`) and `vision/gate_bias_vl.safetensors` from `model.fitq` |
| [`make_unbound_override.hip`](../tools/dsv41-hip/make_unbound_override.hip) | HIP GPU Sign-Damped Dual-Lagrange FITQ Q-bit re-encoder for `nokeepai/DeepSeek-V4.1-Flash-1214-Unbound` |
| [`strixfold_https_proxy.py`](../tools/dsv41-hip/strixfold_https_proxy.py) | Zero-dependency dual-port API-Key streaming reverse proxy (LAN HTTP `:8080` + TLS 1.3 HTTPS `:8443` → `127.0.0.1:18080`, shares `relay/protocol.py`) |
| [`relay/`](../relay/README.md) | Zero-dependency standalone HTTPS relay, OpenAI/Anthropic gateway & mobile-first PWA chat UI (LAN direct + outbound WSS tunnel) |
| [`tools/monitor/`](../tools/monitor/README.md) | Zero-dependency 5-tab real-time 2-node Web Monitoring Dashboard (`~/llm.sh dashboard start`, `:8899`): Overview / Inference / System & Network (IPs, USB4 `40G+40G`, RDMA Gbps & `rx_lost_frames`, GPU/Temp/Fan) / SQLite Usage History / Severity-filtered Logs |
| [`llm.sh`](../tools/dsv41-hip/llm.sh) | Reboot-safe interactive 2-node launcher (`start [524k\|1m\|wide] [--unbound\|--stock] [--index-approx=0..5\|off\|safe\|fast] [--cut-in=on\|off] [--body-mib=32\|128] [--thermal=off\|boost-140w\|summer-120w\|summer-140w]`, auto-detects TCP vs RDMA & pairs `usb4_rdma*`, OOM/USB4/H2H/Linger checks — full option tradeoffs in [`SERVER-OPTIONS.md`](SERVER-OPTIONS.md)) |
| [`set_node0_ip.sh`](../tools/dsv41-hip/set_node0_ip.sh) | Switcher for `node0` IP (`wired` `10.42.0.1` standalone ↔ LAN IP): updates SSH config, `llm.sh`, `pi-agent/models.json`, and re-signs `server.crt` SAN without restarting the LLM |
| [`cluster_power.sh`](../tools/dsv41-hip/cluster_power.sh) | Safe dual-node simultaneous poweroff / reboot helper (`off\|reboot [--dry-run]`): flushes `sf-disk`, syncs disks, and powers off both boxes |
| [`tools/thermal/`](../tools/thermal/README.md) | **Beelink GTR9 Pro only** (hard-refuses other boards): dynamic `120W ↔ 140W` (`RyzenAdj`) & `IT8613E` active/summer fan daemon |
| [`usb4_cable_test.sh`](../tools/dsv41-hip/usb4_cable_test.sh) | Dual-node USB4 40 Gbps cable validator (verifies `20.0 Gb/s × 2` before & after bidirectional load and `0` per-rail frame/packet loss) |
| [`tools/usb4-rdma/`](../tools/usb4-rdma/README.md) | Optional Option 2 toolkit (`usb4_rdma_ctl.sh`, Linux 7.0 `tb_ring_throttling()` backports, `iommu-off`/`iommu-on` toggle, TCP rollback) |
| [`pi_models.template.json`](../tools/dsv41-hip/pi_models.template.json) | Ready-to-use `pi agent` provider configuration (`64K` output, `524K` context, Vision + Reasoning) |
| [`searxng.sh`](../tools/dsv41-hip/searxng.sh) | Auto-updating rootless Podman/Docker SearXNG helper pinned to idle CPU cores (`22-23`) with `1 GiB` RAM cap |
