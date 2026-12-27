# StrixFold (FITQ Edition)

**FITQ-only** DeepSeek-V4.1-Flash-1214 inference engine for **two AMD Strix Halo (`gfx1151`) boxes** connected over dual 40 Gbps USB4 — featuring Pure `TP=2` FITQ `t3`/`t4`/`plain8` HIP kernels, 0-bit lossless FP8/Q4 DSpark speculative decoding, multimodal Vision, 524K–1M context (`sf-disk`), interrupt-driven short-request cut-in, and zero-overhead Unbound v2 support.

> This repository (`akamotaco/StrixFold`) is a **FITQ-only** fork of [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) (originally forked from [TensorFold](https://github.com/ashhart/TensorFold)). All legacy EXL3 paths have been removed.

---

## Models Used

| Role | Hugging Face Repository | Format & Notes |
| --- | --- | --- |
| **Base Model (Required)** | [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) | Standalone `model.fitq` (**439.75 GiB**, SHA-256 `29d25450320eec702b5e39d417ff70cceb3676acf827a3e984d9eb8d7b288dc4`), quantized from `deepseek-ai/DeepSeek-V4.1-Flash-1214`. |
| **FITQ 1.5 Pro Overlay (Optional)** | [`akamotaco/DeepSeek-V4.1-Flash-1214-FITQ15-Pro`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ15-Pro) | Compact **3.52 GB** FITQ 2.0.1 overlay (`1.64 GiB`/node Stock via `--fitq15`) + optional **678 MiB** `unbound_v2/` delta (`5.46 GiB`/node Unbound v2 via `--fitq15-unbound` & [`merge_fitq15_unbound.py`](tools/dsv41-hip/merge_fitq15_unbound.py)): **`+5.5%` AR / `+6.6%` MTP decode**, **`2,408 tok/s` @ 64K prefill** (beats Base 1.0), **`-461 MiB`/rank weights**, 100% lossless 1.0↔1.5 switching. |
| **Uncensored Sidecar (Optional)** | [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) | `4.25 GiB`/node FITQ 1.0 Q-bit override via [`make_unbound_override.hip`](tools/dsv41-hip/make_unbound_override.hip): **0.0% speed loss**, **0 MiB extra VRAM**. |

### Why FITQ 1.5 (1.0 + 2.0 Hybrid) Instead of Full FITQ 2.0?

Re-quantizing all 560B parameters of DeepSeek-V4.1-Flash-1214 (384 routed MoE experts × 40 layers) into **Full FITQ 2.0** is Pareto-inferior on 2× AMD Strix Halo (`gfx1151`, LPDDR5X UMA):

- **90/10 Storage-vs-Bandwidth Asymmetry**: Routed MoE experts (`t3`, 3.0 bpw) occupy **~90% of checkpoint storage (>200 GB)**, yet only 6/384 experts activate per token and StrixFold's native `t3` `sdot4`/`WMMA_I8` kernels already saturate LPDDR5X bandwidth. Meanwhile, the 241 dense/attention/LM-head projections represent **<10% of storage** yet dominate dense per-token decode bandwidth (`shared_experts` FP8, `head` `plain8`, `attn.{wq_b,wo_a,wo_b}` `t4`).
- **Avoiding Full FITQ 2.0 Format Overhead on MoE & KV-Critical Layers**: Full FITQ 2.0.1 requires Block-128 dynamic A8 rescaling (`a8_block_size = 128`) and FP32 `s_row` everywhere — adding extra per-block dequant/rescaling work inside 384 routed MoE GEMMs and forfeiting StrixFold's 1-launch fused FP8 WMMA kernel on tiny KV-critical projections (`attn.wq_a`, `attn.wkv`, `engram.wkv`).
- **Best of Both Worlds (`1.0 + 2.0` Hybrid)**: **FITQ 1.5 Pro** leaves the untouched Base FITQ 1.0 routed MoE (`t3`) and lossless FP8 KV/Engram projections intact on disk, upgrades **only the 241 highest-leverage projections** directly from original FP8/BF16 weights into FITQ 2.0.1 (including `wo_a` `rot_in=1024`, `+2.9–4.9 dB` SQNR) on a single workstation GPU (~15 min), and delivers **faster decode (`+5.5%` AR / `+6.6%` MTP), faster prefill (`2,408 tok/s` @ 64K with Pack A–D), lower VRAM (`-461 MiB/rank`), and instant lossless 1.0 ↔ 1.5 switching** (`~/llm.sh start wide --fitq15` / `--fitq15-unbound` vs `--stock` / `--unbound`) via a compact sidecar.

```bash
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw --local-dir ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw
cd ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw && sha256sum -c model.fitq.sha256
```

---

## Verified Performance Summary (120W Balanced)

Measured on **2 × Beelink GTR9 Pro** (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X × 2, 80G USB4-over-RDMA, ROCm 10.1 / HIP 7.16, Linux 7.0 `kho=off`, Zig 0.17.0, `wide --fitq15-unbound` `524K ctx / 2M pool / 4 streams`, **120W Balanced quiet mode**) on **`deploy 31f5ba8916bd` / `kit a9b8c9517604`** (`PREFILL_CHUNK=8192` `2×4096` split-zip, compact RDMA slab `COLL_SLOT_KIB=4352` + zero-copy direct RDMA `4×160 MiB + 496 MiB` Engram direct, `DECODE_DIRECT=1`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, **`ENGRAM_MLOCK=1`** [`1,534 / 1,790 MiB` locked, `VmSwap = 0`], **`ENGRAM_L1_CACHE_PCT=80`** [`R0=512 / R1=768 MiB`], early decode Engram AIO, fused `aux.sparse_attn_rot1024` & `aux.hc_mix_pf_c`/`hc_finish_c`, W8A8 RHT-128 WMMA + INT8-QK FlashAttention Vision tower):

### Core Throughput & Latency (120W)

| Workload | Throughput / Latency | Verification |
| --- | ---: | --- |
| **Code Decode (`400t` LRU / `128t` RB-Tree, MTP)** | **`73.00` / `70.95 tok/s`** | `AR==MTP` 0-bit SHA match (`dsv41-fitq15-unbound`; FITQ 1.0: `86.84` / `66.61`) |
| **Prose / Korean Decode (`300t` / `200t`, MTP)** | **`56.84` / `46.79 tok/s`** | `AR==MTP` 0-bit SHA match (`+5.1%` / `+2.4%` vs FITQ 1.0 `367d5097f`) |
| **Pure AR Decode (`0K` → `142K`, `draft=off`)** | **`37.10–37.66` (`0K`) → `38.37` (`32K`) / `36.05` (`142K`) tok/s** | **`26.1–27.8 ms/tok`**, **`+5.0%–+6.8%`** vs FITQ 1.0 (`32K` `+25.7%` after `mlock`) |
| **2-Stream Parallel (`2 × 200t`, MTP)** | **`91.86 agg` (`100.33 sum`) tok/s** | `400` tokens in `4.35 s`, **`2/2` `B2==B1`** 0-bit match |
| **4-Stream Parallel (`4 × 200t`, MTP)** | **`112.51 agg` (`125.29 sum`) tok/s** | `800` tokens in `7.11 s`, **`4/4` `B4==B1`** 0-bit match |
| **Cold Prefill (`16K`–`142K`, Real Code)** | **`2,302` – `2,318 tok/s`** *(120W quiet!)* | `8K` split-zip + Pack A–D + `mlock` + `INDEX_APPROX=3`, **`cached=0`** |
| **Long-Context Cold Prefill (`297K` / `429K`)** | **`2,277.2` / `2,230.7 tok/s`** *(120W)* | **`+15.8%` / `+19.9%`** (`-17.3 s` / `-40.1 s`) vs prior `4K` 120W |
| **Cold Prefill (`59K`, Synthetic Log)** | **`2,373.0 tok/s`** *(120W)* | `24.93 s` TTFT, **`+7.6%`** vs prior `4K` 120W (`cached=0`) |
| **Short-Request Cut-In (during `81.7K` Prefill)** | **`4.62 s` TTFT** *(bg `35.79 s`)* | Interrupt-driven (`<= 8192t`, `8K` chunk boundary; `--prefill-chunk=4096` for `~2.1 s` cut-in) |
| **Vision 32L ViT (`1680×1050` PNG)** | **`636 ms`** (`3×` **`596.7 ms/img`**) | W8A8 RHT-128 WMMA + INT8-QK FlashAttn (**`636 MiB`** on GPU) |
| **Vision E2E (`1×` Cold / Cache-Hit / `3×` Burst)** | **`1.52 s` / `1.04 s` / `3.57 s` (`1.19 s/img`)** | `1680×1050` PNG (`636 MiB` W8A8 ViT) |
| **2-Node GPU Symmetry, Memory & Link Health** | **`node0 99.6% (119.2W)` vs `node1 99.7% (118.7W)`** | **`-0.13%p`** gap across 1.14M tokens (`VmSwap = 0 kB`, `pswpout = 0`, RDMA `0/0` lost frames, `0` warnings) |

### Cold Prefill Scaling (`2K` → `429K`, `31f5ba8916bd`, 120W Balanced, `cached=0`)

| Context / Corpus | Prompt Tokens | Prior `4K` 120W (`d6d8e8c56` / `48498e7c`) | Prior `8K` 120W (`367d5097f`, 1.0) | **Latest `8K` + `mlock` 120W (`31f5ba891`, 1.5 Pro)** | **Latest Cold TTFT (120W)** | Gain vs Prior `4K` 120W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`2K`** *(Zig/HIP Code)* | `2,481` | — | `1,491.6 tok/s` (`1.66 s`) | **`1,580.5 tok/s`** | **`1.57 s`** | **`+6.0%`** *(vs `367d5097f`)* |
| **`8K`** *(Zig/HIP Code)* | `7,537` | `1,867.8 tok/s` (`4.54 s`) | `2,103.3 tok/s` (`3.58 s`) | **`2,111.5 tok/s`** | **`3.57 s`** | **`+13.0%`** |
| **`16K`** *(Zig/HIP Code)* | `18,429` | `2,081.7 tok/s` (`7.92 s`) | `2,199.4 tok/s` (`8.38 s`) | **`2,301.9 tok/s`** | **`8.01 s`** | **`+10.6%`** (`+4.7%` vs `367d`) |
| **`32K`** *(Zig/HIP Code)* | `32,536` | `2,099.3 tok/s` (`15.45 s`) | `2,321.3 tok/s` (`14.02 s`) | **`2,315.6 tok/s`** | **`14.05 s`** | **`+10.3%`** (`-1.40 s`) |
| **`64K`** *(Zig/HIP Code)* | `68,156` | `2,092.9 tok/s` (`32.38 s`) | `2,293.7 tok/s` (`29.71 s`) | **`2,314.7 tok/s`** | **`29.44 s`** | **`+10.6%`** (`-2.94 s`) |
| **`128K+`** *(Zig/HIP Code)* | `141,682` | `2,046.7 tok/s` (`68.41 s`) | `2,299.7 tok/s` (`61.61 s`) | **`2,317.5 tok/s`** | **`61.14 s`** | **`+13.2%`** (`-7.27 s`) |
| **`64K`** *(Synthetic Log)* | `59,151` | `2,204.9 tok/s` (`26.77 s`) | `2,351.8 tok/s` (`25.15 s`) | **`2,373.0 tok/s`** | **`24.93 s`** | **`+7.6%`** (`-1.84 s`) |
| **`290K`** *(Zig/HIP Code)* | `296,723` | `1,966.7 tok/s` (`147.59 s`) | `2,264.4 tok/s` (`131.04 s`) | **`2,277.2 tok/s`** | **`130.30 s`** | **`+15.8%`** (`-17.3 s`) |
| **`432K`** *(Zig/HIP Code)* | `429,072` | `1,859.9 tok/s` (`232.45 s`) | `2,212.2 tok/s` (`193.96 s`) | **`2,230.7 tok/s`** | **`192.35 s`** | **`+19.9%`** (`-40.1 s`) |

### Context Depth Decode & Warm-Hit Scaling (`0K` → `142K`, `31f5ba8916bd`, 120W)

| Context Depth | Prompt Tokens | Warm KV-Hit TTFT | Pure AR (`tg128`) | DSpark MTP (`tg128`) | `AR == MTP` |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`0K`** | `31` | — | **`37.10`–`37.66 tok/s`** (`26.6–27.0 ms`) | **`73.00`** *(400t LRU)* / **`70.95`** *(128t RB-Tree)* | `True` |
| **`2K`** | `2,481` | `0.64 s` (`2,048` hit) | **`36.83 tok/s`** (`27.2 ms`) | **`88.25 tok/s`** | `True` |
| **`8K`** | `7,537` | `0.98 s` (`6,144` hit) | **`37.10 tok/s`** (`27.0 ms`) | **`98.52 tok/s`** | `True` |
| **`16K`** | `18,429` | `1.27 s` (`16,384` hit) | **`35.98 tok/s`** (`27.8 ms`) | **`89.74 tok/s`** | `True` |
| **`32K`** | `32,536` | `1.29 s` (`30,720` hit) | **`38.37 tok/s`** (`26.1 ms`) | **`98.37 tok/s`** | `True` |
| **`64K`** | `68,156` | `0.80 s` (`67,584` hit) | **`38.23 tok/s`** (`26.2 ms`) | **`86.70 tok/s`** | `True` |
| **`128K+`** | **`141,682`** | **`0.62 s`** (`141,312` hit) | **`36.05 tok/s`** (`27.7 ms`) | **`97.95 tok/s`** | `True` |

> Full benchmark details — including the `2K` → `4K` → `8K` Pack A–D progression, FITQ 1.5 Pro Apex vs. FITQ 1.0 ablation, `280K`/`510K` ultra-long context stress tests, Vision W8A8 WMMA breakdown, and Dual USB4 TCP vs. 80G RDMA comparisons — are in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

---

## Quickstart: Bare Boxes to First Chat (5 Steps)

Full copy-paste walkthroughs: [`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md) and [`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md).

1. **OS & Kernel Prep (both `node0` & `node1`)**:
   - Install ROCm 10.x + 124 GiB GTT kernel options (`amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856`). On Linux 7.0+, **add `kho=off`** to recover ~13.3 GiB/node.
   - Enable `systemd` Linger on **both** boxes so closing SSH never stops the cluster:
     ```bash
     sudo loginctl enable-linger "$USER"
     ```
2. **Link the Two Boxes**:
   - Connect **2 × certified 40 Gbps USB4 cables** and configure passwordless SSH (`node0` & `node0-lan`) from `node1` ([`GETTING-STARTED.md §3`](docs/GETTING-STARTED.md#3-link-the-two-boxes)).
   - *(Optional, max speed)*: Add a direct 10GbE Ethernet cable (`10.42.0.1` ↔ `10.42.0.2`) and install [`tools/usb4-rdma/`](tools/usb4-rdma/README.md) (`./usb4_rdma_ctl.sh build && sync-node0 && install`). Validate 40G+40G & 0 lost frames with [`tools/dsv41-hip/usb4_cable_test.sh`](tools/dsv41-hip/usb4_cable_test.sh).
3. **Clone, Build & Prepare FITQ Inputs (`node1`)**:
   ```bash
   git clone https://github.com/akamotaco/StrixFold.git ~/ai/StrixFold && cd ~/ai/StrixFold
   # Build Triton AOT kit once (if ~/tfp/tri/kit/gfx1151 does not exist yet):
   (cd tools/dsv41-hip/tri && ~/venvs/triton/bin/python aot_build.py \
     ../../../zig/src/families/dsv41/fixtures/launches.json ~/tfp/tri/kit/gfx1151 \
     --extra ../../../zig/src/families/dsv41/fixtures/derived_launches.json --jobs 8)
   tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Doptimize=ReleaseFast
   ```
   Download `model.fitq`, convert to TP2 `rank0`/`rank1` caches (`prepare_fitq_inputs.cpp`), extract Vision (`extract_fitq_vision.py`), optionally build the Unbound v2 sidecar ([`docs/UNCENSORED.md`](docs/UNCENSORED.md)), sync to `node0`, and deploy (`deploy_rank0.sh`).
4. **Setup API-Key Proxy (`node0`, once) & Link Helper Scripts (`node1`)**:
   - Install `strixfold-https-proxy.service` on `node0` ([`docs/DEEPSEEK-1214.md §6.1`](docs/DEEPSEEK-1214.md#61-api-key-http--https-proxy-setup-on-node0-once)).
   - Link the one-click helpers on `node1`:
     ```bash
     ln -sf ~/ai/StrixFold/tools/dsv41-hip/llm.sh ~/llm.sh
     ln -sf ~/ai/StrixFold/tools/dsv41-hip/set_node0_ip.sh ~/set_node0_ip.sh
     ln -sf ~/ai/StrixFold/tools/dsv41-hip/cluster_power.sh ~/cluster_power.sh
     ```
5. **Run, Monitor & Power Off Safely (`node1`)**:
   ```bash
   ~/llm.sh start wide --unbound   # Profiles: 524k | 1m | wide; Weights: --stock | --unbound (1.0) | --fitq15 | --fitq15-unbound (1.5 Pro)
   ~/llm.sh test                   # Verify API Key + live streaming response
   ~/llm.sh dashboard start        # Optional real-time 2-node web dashboard (:8899)
   ~/cluster_power.sh off          # Flush sf-disk and power off both boxes safely
   ```

> Launch profile details, FITQ kernel architecture, and full operations tooling reference are in **[`docs/ARCHITECTURE-AND-TOOLING.md`](docs/ARCHITECTURE-AND-TOOLING.md)**.

---

## Troubleshooting

### "40 Gbps" Labeled Cables Dropping to 20 Gbps or Losing Frames Under Load

Marginal `USB4 40Gbps` cables often silently downshift to `10.0 Gb/s × 2` (`20 Gbps`) after reboot/H2H reset, or pass idle link negotiation at `40 Gbps` yet drop frames under sustained bidirectional traffic (`70–100+ Gbps`).

1. **Check negotiated link speed on both nodes** (both `0-2` and `1-2` must report `20.0 Gb/s x2` RX and TX):
   ```bash
   for d in /sys/bus/thunderbolt/devices/*-*; do
     [ -f "$d/rx_speed" ] && printf "%-6s rx=%-10s x%s | tx=%-10s x%s\n" \
       "$(basename "$d")" "$(cat "$d/rx_speed")" "$(cat "$d/rx_lanes")" \
       "$(cat "$d/tx_speed")" "$(cat "$d/tx_lanes")"
   done
   ```
2. **Validate under bidirectional load** with [`tools/dsv41-hip/usb4_cable_test.sh`](tools/dsv41-hip/usb4_cable_test.sh) (checks `20.0 Gb/s × 2` before/after load and confirms `0` RX/TX drops or RDMA `rx_lost_frames` per rail):
   ```bash
   ./tools/dsv41-hip/usb4_cable_test.sh node0-lan 10.42.0.1        # RDMA (auto)
   ./tools/dsv41-hip/usb4_cable_test.sh node0-lan --mode tcp       # TCP (iperf3)
   ```
3. **Fix**:
   - **Check USB-C connector orientation first!** Although USB-C is electrically symmetric by spec, at 40 Gbps (20 Gb/s × 2) minor pin-pair impedance / retimer asymmetry can cause a healthy cable to train at `20.0 Gb/s × 2` yet drop thousands of frames (`crc=1 overrun=0`, half-speed `~32 Gb/s` UNIDIR / failing BIDIR) when plugged in upside-down, and immediately return to `~71 Gb/s` UNIDIR / `122+ Gb/s` BIDIR with **`0` lost frames** when flipped 180°. Flip one end of the suspect cable 180°, re-run `usb4_cable_test.sh`, and mark the working side.
   - If flipping does not fix it, isolate port vs. cable one cable at a time and replace any failing cable with a short (0.3–0.8 m) USB-IF / Thunderbolt 4 certified passive 40G/80G cable.

### Cluster Stops When Closing the Last SSH / PuTTY Session (`systemd` Linger)

- **Cause**: With `SPAWN_UNIT=1`, `rank 0` and `rank 1` run under `user@<uid>.service`. If `Linger=no` on either node, closing the last interactive SSH session stops `user@<uid>.service` and brings down the cluster.
- **Fix (permanent across reboots, run on BOTH `node0` and `node1`)**:
  ```bash
  sudo loginctl enable-linger "$USER"
  loginctl show-user "$USER" -p Linger   # expect: Linger=yes
  ```

---

## Documentation & Guides

- **[`docs/SERVER-OPTIONS.md`](docs/SERVER-OPTIONS.md)** — Complete server startup options guide (`llm.sh` CLI flags & `serve.conf` keys, pros/cons & tradeoffs: profiles, `--index-approx`, `--thermal`, `--thinking*`, penalties, `--cut-in`, Vision limits — Korean).
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full Wave 1+2 (`70K`–`510K`) & Phase 9D (`0K`–`128K` AR/MTP, TCP vs. RDMA `120W`/`140W`) benchmarks and 80G USB4 topology.
- **[`docs/ARCHITECTURE-AND-TOOLING.md`](docs/ARCHITECTURE-AND-TOOLING.md)** — Launch profiles (`524k`/`1m`/`wide`), FITQ HIP kernel architecture (`fitq_moe`, `fp8`, `fitq_linear`, `aux`, Engram AIO), and operations tooling reference (`llm.sh`, `relay/`, `tools/monitor/`, `tools/thermal/`).
- **[`docs/POST-9D-OPTIMIZATION-ISSUES.md`](docs/POST-9D-OPTIMIZATION-ISSUES.md)** — Post-Phase 9D Wave 1 & Wave 2 (`OPT-1`–`OPT-10`) profiling, kernel ablations, 0-bit verification, and `524K` stress test log (Korean).
- **[`docs/FITQ-OPTIMIZATION-REPORT.md`](docs/FITQ-OPTIMIZATION-REPORT.md)** — Full Phase 1–9D engineering log & profiling report (Korean, Sections 1–41).
- **[`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md)** & **[`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md)** — End-to-end two-box setup, FITQ bundle preparation, Vision extraction, and proxy install.
- **[`docs/UNCENSORED.md`](docs/UNCENSORED.md)** — Generating and running the zero-overhead Unbound v2 FITQ Q-bit override sidecar.
- **[`docs/AGENTS.md`](docs/AGENTS.md)**, **[`docs/api.md`](docs/api.md)**, **[`docs/HARDWARE.md`](docs/HARDWARE.md)**, **[`docs/TUNING.md`](docs/TUNING.md)** — Recommended agent sampling, OpenAI/Anthropic API reference, and BIOS/ROCm tuning.

---

## Credits & License

- **Base Model**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT) · **FITQ**: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) / [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)
- **Unbound Override**: [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
- **USB4-over-RDMA**: [`gufo-org/donnerkeule`](https://github.com/gufo-org/donnerkeule) ([`STRIX_HALO_BOARDS.md`](https://github.com/gufo-org/donnerkeule/blob/main/docs/STRIX_HALO_BOARDS.md)), forked from [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs)
- **Upstream Engine**: [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold), [ashhart/TensorFold](https://github.com/ashhart/TensorFold), [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold)
- See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
