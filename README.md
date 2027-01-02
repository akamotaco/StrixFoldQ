# StrixFoldQ — Pure FITQ 2.0

Native AMD HIP (`gfx1151`) **Pure FITQ 2.0 (`3.25 bpw`)** inference engine for **`DeepSeek-V4.1-Flash-1214`** across **two 128 GB AMD Strix Halo boxes** connected over Dual 40 Gbps USB4.

---

## 1. Purpose

StrixFoldQ runs the full **DeepSeek-V4.1-Flash-1214** model (including 3-layer **DSpark MTP** speculative decoding, **Engram** NVMe memory, and multimodal **W8A8 Vision**) on a pair of consumer 128 GB Strix Halo mini-PCs with:

- **100% Native HIP execution (`233` kernels, `0` register spills, `0` active Triton launches, `0` active FP8 weight kernels)**
- **Pure FITQ 2.0 Block-128 Mixed-Code TP=2** across routed MoE (`fq0p75..fq4`), attention/shared/head linears (`fq3p5..plain8`), and DSpark MTP (`fq2` MoE + `fq4` linears)
- **`524K` context / `1M` KV pool / `4` concurrent streams**, `1.0 GiB` RAM + `64 GiB` NVMe prefix cache (`sf-disk`), and zero-overhead Pure FITQ 2.0 Unbound v2 sidecar support

> Forked from [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) / [TensorFold](https://github.com/ashhart/TensorFold). Archived legacy branches are kept separately on `fitq-1.0` and `fitq-1.5`.

---

## 2. Test Hardware & Prerequisites

### Tested Cluster

| Component | Verified Specification |
| --- | --- |
| **Compute Nodes** | **2 × Beelink GTR9 Pro** (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X UMA each) |
| **Interconnect** | **2 × certified 40 Gbps USB4 cables** (dual-rail 80 Gbps) + optional direct **10GbE Ethernet** (`10.42.0.1` ↔ `10.42.0.2`) for USB4-over-RDMA |
| **OS & Toolchain** | Ubuntu 26.04 / Linux `7.0` (`kho=off`), ROCm `10.1` / HIP `7.16`, Zig `0.17.0` |
| **Disk Space** | `node1` (build/rank1): ~550 GB free · `node0` (serve/rank0): ~360 GB free |

### Required Model Files

| Role | Hugging Face Repository | Notes |
| --- | --- | --- |
| **Base Checkpoint (Required)** | [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) | Main FITQ 2.0 shards (`00001..00055`) + Engram (`00064..00065`). Skip `00056..00063` (`-27 GiB`). |
| **Companion Pack (Required for MTP/Vision; Optional Unbound v2)** | [`akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold) | **Stock (`~4.7 GiB`)**: Pure FITQ 2.0 MTP `rank{0,1}of2-mtp-full-fq2.bin` (`1.89 GiB × 2`, `0` FP8 keys) + `vision/` (`0.90 GiB`). **Optional Unbound v2 (`+10.1 GiB`)**: `unbound_v2/rank{0,1}of2-fitq2-325-unbound.bin`. |

---

## 3. Installation

Full step-by-step instructions are in [`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md) and [`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md).

### Step 1 — OS & Kernel Setup (Both `node0` & `node1`)

1. Install ROCm 10.x and enable 124 GiB GPU GTT in `/etc/default/grub` (on Linux 7.0+, **include `kho=off`**):
   ```text
   amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856 kho=off
   ```
   Run `sudo update-grub && sudo reboot`.
2. Enable `systemd` Linger and apply Strix Halo memory-management tuning (see [Troubleshooting](#5-troubleshooting)).
3. Connect **2 × 40 Gbps USB4 cables**, set up passwordless SSH (`node0` & `node0-lan`) from `node1`, and *(optional)* install USB4-over-RDMA ([`tools/usb4-rdma/README.md`](tools/usb4-rdma/README.md)). Validate links with `./tools/dsv41-hip/usb4_cable_test.sh`.

### Step 2 — Download Models (`node1`)

```bash
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --local-dir ~/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --exclude "model-00056-*" "model-00057-*" "model-00058-*" "model-00059-*" \
              "model-00060-*" "model-00061-*" "model-00062-*" "model-00063-*"

hf download akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold \
    --local-dir ~/models/fitq2-325-companion
(cd ~/models/fitq2-325-companion && sha256sum -c SHA256SUMS)
```

### Step 3 — Build Engine & Prepare TP=2 Rank Caches (`node1`)

```bash
git clone https://github.com/akamotaco/StrixFoldQ.git ~/ai/StrixFold && cd ~/ai/StrixFold

# Build native HIP binaries + kernel kit (see docs/DEEPSEEK-1214.md §2 for one-time AOT kit setup)
tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Doptimize=ReleaseFast

# Build TP=2 Pure FITQ 2.0 rank caches + Engram metadata
python3 tools/dsv41-hip/build_fitq2_cache.py \
    --in-dir ~/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --out-rank0 ~/models/tf-port/fitq2-325/rank0/rank-cache/rank0of2-fitq2-325.bin \
    --out-rank1 ~/models/tf-port/fitq2-325/rank1/rank-cache/rank1of2-fitq2-325.bin \
    --mtp-rank0 ~/models/fitq2-325-companion/mtp_fq2/rank0of2-mtp-full-fq2.bin \
    --mtp-rank1 ~/models/fitq2-325-companion/mtp_fq2/rank1of2-mtp-full-fq2.bin \
    --write-engram-json ~/models/tf-port/fitq2-325/engram/engram_fitq.json
```

Copy `vision/*` into `~/models/tf-port/fitq2-325/vision/` (and `vision/gate_bias_vl.safetensors` into `$DS_KIT/vision/`), optionally copy `unbound_v2/rank{0,1}of2-fitq2-325-unbound.bin` into `$BUNDLE/sidecars/`, sync `rank0` to `node0`, and deploy both nodes (`tools/dsv41-hip/deploy_rank0.sh`).

### Step 4 — Link Helpers & Start Serving (`node1`)

```bash
ln -sf ~/ai/StrixFold/tools/dsv41-hip/llm.sh ~/llm.sh
ln -sf ~/ai/StrixFold/tools/dsv41-hip/cluster_power.sh ~/cluster_power.sh

~/llm.sh start wide --fitq2             # Stock Pure FITQ 2.0 (3.25 bpw, 524K / 2M KV pool / 1.0G+64G cache)
~/llm.sh start wide --fitq2-unbound     # Unbound v2 sidecar (in-place patch)
~/llm.sh test                           # Verify live streaming API response
~/cluster_power.sh off                  # Flush prefix cache & safely power off both boxes
```

---

## 4. Benchmarks

Measured on **2 × Beelink GTR9 Pro** (`gfx1151`, 128 GB LPDDR5X UMA × 2, **120W quiet mode**, 80G USB4-over-RDMA, Linux 7.0 `kho=off`, ROCm 10.1 / HIP 7.16) running **DeepSeek-V4.1-Flash-1214 Pure FITQ 2.0 (`3.25 bpw`) + `fq2`/`fq4` DSpark MTP** (`deploy 5da38aa18e39`, `524K ctx / 1M KV pool / 4 streams`, `PREFILL_CHUNK=8192`, `INDEX_APPROX=3`, `GRAPHS=1`, `L2_PREFETCH=1`, `MOE_PREFILL_BF16=1`, `DECODE_FP16_GATHER=draft`, `ATTN_SPLITS_PAR4=draft`, `1.0 GiB` RAM + `64 GiB` NVMe prefix cache, W8A8 Vision ON, Unbound v2 sidecar ON).

- **Methodology**: Streaming SSE (`stream=true`); `Cold Prefill = prompt_tokens / TTFT` with unique session prefix (`cached_tokens = 0`); `Decode = (completion_tokens - 1) / (t_last - t_first)`. Every AR (`draft=false`) vs MTP (`draft=true`) pair verified **13/13 bit-exact SHA-256 token parity** (`0` eager graph fallbacks).

### Cold Prefill & Context-Depth Scaling (`2K → 443K`, `cached_tokens = 0`, 120W)

Real repository source code context + Python coding task (`tg200`, `temperature=0`):

| Depth | Prompt tok | Cold TTFT | Cold Prefill | Warm KV-Hit TTFT | Decode AR (`draft=off`) | Decode MTP (`draft=on`) | MTP Acc. (`tok/rnd`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2K** | `2,097` | `1.36 s` | **`1,545.0 tok/s`** | `1.28 s` *(0 hit)* | `32.42 tok/s` | **`88.35 tok/s`** | `93.0%` (`5.13`) |
| **4K** | `4,306` | `2.28 s` | **`1,888.3 tok/s`** | **`0.42 s`** *(4K hit)* | `32.40 tok/s` | **`74.80 tok/s`** | `75.9%` (`4.44`) |
| **8K** | `9,123` | `4.22 s` | **`2,164.1 tok/s`** | `0.83 s` *(8K hit)* | `32.21 tok/s` | **`74.32 tok/s`** | `76.8%` (`4.26`) |
| **16K** | `18,568` | `8.16 s` | **`2,275.4 tok/s`** | **`0.40 s`** *(18K hit)* | `32.31 tok/s` | **`84.13 tok/s`** | `87.8%` (`5.00`) |
| **32K** | `37,133` | `15.85 s` | **`2,342.6 tok/s`** | **`0.50 s`** *(36K hit)* | `32.08 tok/s` | **`75.08 tok/s`** | `80.4%` (`4.26`) |
| **64K** | `72,502` | `30.91 s` | **`2,345.2 tok/s`** | `0.82 s` *(70K hit)* | `32.11 tok/s` | **`72.20 tok/s`** | `81.1%` (`4.08`) |
| **128K** | `149,190` | `63.40 s` | **`2,353.3 tok/s`** | `1.18 s` *(144K hit)* | `31.94 tok/s` | **`74.27 tok/s`** | `80.5%` (`4.35`) |
| **443K** | `453,899` | `200.95 s` | **`2,258.7 tok/s`** | **`1.10 s`** *(442K hit)* | `31.41 tok/s` | **`64.00 tok/s`** | `70.0%` (`3.85`) |

> On identical controlled 2-node A/B prompts (`07f2e1e7d` → `5da38aa18`, **9/9 FP32 `prompt_logits` SHA-256 0-bit exact**), Hybrid `BM=64/128` + NT MoE prefill and fused `wq_a+wkv` `pair2` kernels cut prefill latency by **`-3.0%` avg** (`p48 -4.5%`, `p4096 -2.3%`, `p8192 -3.1%`, `p16384 -4.0%`, `7.27 s → 6.98 s`, `0` decode regression), pushing live 120W sustained Cold Prefill to **`2,343–2,353 tok/s`** (`32K–128K`) and **`2,259 tok/s`** at **`443K`** (`453,899` tokens). With `140W` boost (`thermal_ctl.sh boost-140w`), Cold Prefill exceeds **`2,500+ tok/s`**.

### Domain-Specific 1-Stream Decode (AR vs. MTP, `0K`, 120W)

| Workload | Sampling | Output tok | AR (`draft=off`) | MTP (`draft=on`) | Speedup | MTP Acc. (`tok/rnd`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Code** *(Python LRU Cache)* | `T=0` | `320` | `32.42 tok/s` | **`69.51 tok/s`** | **`2.14×`** | `72.7%` (`3.76`) |
| **Korean Reasoning** *(Thinking ON)* | `T=0`, `effort=high` | `600` | `32.46 tok/s` | **`61.99 tok/s`** | **`1.91×`** | `65.8%` (`3.14`) |
| **Korean Prose (한국어 산문)** | `T=0` | `320` | `32.40 tok/s` | **`42.68 tok/s`** | **`1.32×`** | `63.0%` (`1.66`) |
| **Korean Prose (한국어 산문)** | `T=0.6`, `p=0.95` | `320` | `32.39 tok/s` | **`41.00 tok/s`** | **`1.27×`** | `56.1%` (`1.61`) |
| **English Prose** *(Tech Essay)* | `T=0` | `320` | `32.24 tok/s` | **`47.97 tok/s`** | **`1.49×`** | `59.3%` (`2.27`) |

### Concurrency Scaling (`c=1, 2, 4`, MTP ON, `256 tok/stream`, `T=0`, 120W)

| Concurrency | Per-Stream Avg | Aggregate Decode (Wall) | Sum of Streams | Burst (`tot/wall`) | MTP Acc. (`tok/rnd`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`c=1` (Code)** | **`79.21 tok/s`** | **`79.14 tok/s`** | `79.21 tok/s` | `75.21 tok/s` | `80.3%` (`4.34`) |
| **`c=2` (Code)** | **`51.25 tok/s`** | **`96.72 tok/s`** | `102.50 tok/s` | `93.35 tok/s` | `83.0%` (`3.85`) |
| **`c=4` (Code)** | **`33.16 tok/s`** | **`116.82 tok/s`** | `132.63 tok/s` | `114.53 tok/s` | `84.7%` (`3.51`) |
| **`c=4` (Mixed Code/EN/KO)** | **`30.18 tok/s`** | **`82.50 tok/s`** | `120.71 tok/s` | `81.73 tok/s` | `80.4%` (`2.26`) |

### Memory Footprint & Execution Profile

| Metric | Measured Value | Details |
| --- | ---: | --- |
| **Weights Loaded / Node** | **`108.08 GiB`** | `rank0` & `rank1` (`int8row` embed + FITQ 2.0 main & `fq2`/`fq4` MTP) |
| **Unbound v2 Sidecar (`5.03 GiB`/node)** | **`0 MiB`** extra VRAM | `568/568` entries patched in-place at load time, `0` warnings |
| **Free UMA RAM (`NonCmaAvail`)** | **`6.05 / 6.19 GiB`** *(init)* · **`5.48 / 5.54 GiB`** *(post-443K)* | `node0 / node1` with `1M` KV pool, W8A8 Vision (`636 MiB`), Engram (`512/768 MiB` row cache + `732.4 MiB` pinned scales), **`VmSwap = 0 kB`** on both nodes (post-`747K` cold tokens, `428,786` RDMA collectives `host = 0`) |
| **Kernel Execution Profile** | **`233`** native HIP kernels · **`0`** spills | **`0`** active Triton launches, **`0`** active FP8 launches, **`0`** `isa-lint`, **`0`** runtime warnings |

> Full profiling logs, kernel breakdown, and detailed benchmarks: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## 5. Troubleshooting

### 1. Linux 7.0+ Missing ~13.3 GiB RAM (`CmaFree`)
Linux 7.0 enables Kexec Handover (`KHO`), reserving ~13.3 GiB of CMA memory per node that AMDGPU GTT cannot allocate.
- **Fix (both nodes)**: Add `kho=off` to `GRUB_CMDLINE_LINUX_DEFAULT`, run `sudo update-grub && sudo reboot`, and verify `CmaFree: 0 kB` in `/proc/meminfo`.

### 2. USB4 40 Gbps Cable Not Linking, Downshifting to 20 Gbps, or Dropping Frames
Marginal USB4 cables — or **Thunderbolt 5 (80G/120G)** cables whose USB PD 3.1 Gen 4 eMarker / pin-pair asymmetry interacts sensitively with Strix Halo's USB4 v1 / Parade `PS8833` retimers — may fail to enumerate on cold boot (`link=none`), train at `10.0 Gb/s × 2` (`20 Gbps`), miss retimer `2.2`, or emit `hw_flags=0xb crc=1 overrun=0` frame drops under sustained bidirectional traffic.
- **Check**: Stop the LLM service first (`~/llm.sh stop`), then run `./tools/dsv41-hip/usb4_cable_test.sh node0-lan 10.42.0.1 --seconds 5` and confirm both links (`0-2`, `1-2`) stay at `20.0 Gb/s × 2` with `0` lost frames (`lost=+0`) across all 8 RDMA rails.
- **Fix (Connector Orientation Matters!)**: Always try **flipping one (or both) ends of the suspect USB-C connector 180°** before discarding a cable, and if hotplugging leaves a known-good link stuck at `20 Gbps`, run `sudo /usr/local/sbin/gtr9-usb4-h2h apply` on **both** nodes to ACPI-reset the USB4 host routers. Once a cable passes with `0` lost frames, **mark the top face of both USB-C plugs** (tape/dot) so you never lose the winning orientation.
  - **Verified TB5 Field Case (`2 × Beelink GTR9 Pro`, `amd_iommu=off`, patch `0008`)**: A Thunderbolt 5 cable that initially suffered heavy physical CRC loss (`>58,000` `crc=1 overrun=0` drops in 20 s, collapsing `4 MiB BIDIR` to `36–66 Gbps`) jumped immediately after matching USB-C plug orientation to **`121.27 Gbps` (`4 MiB BIDIR`) · `115.01 Gbps` (`1 MiB BIDIR`) · `98.69 Gbps` (`256K BIDIR`) · `69.76 Gbps` (`4 MiB UNIDIR`)** with **`0` lost frames across all 8 RDMA rails (~256 GB sustained)** and `0` kernel RX errors. In subsequent **19-hour live TP=2 LLM serving** (~5.7 billion RDMA frames / ~22 TB transferred across both nodes), cumulative `rx_lost_frames` totaled just **14 frames** (`node0: 0/0/4/2`, `node1: 4/4/0/0` — a **99.4% reduction** vs. 2,462 before the orientation fix, with `0` host fallbacks).
  - If a cable still fails in all orientations (or shows cold-boot `link=none`), prefer short (**0.3–0.8 m**) USB-IF / Intel **USB4 40G or TB4 certified passive** cables (Strix Halo hardware is capped at 40 Gbps USB4 v1 per port; always verify cold-boot enumeration once when adopting a TB5 cable).

### 3. USB4-over-RDMA Primary-Cable Frame Drops Under Bidirectional Stress (`ib_write_bw -b`)
In stock `gufo-org/donnerkeule`, native data striping spreads across all 4 rails (both cables), but `tbv_select_native_control_path_for_qp_locked()` only walks `tqp->rail->peer` (the primary cable's 2 rails). Under 110–125 Gbps bidirectional stress, all `SEND_ACK` control frames land on the primary cable's RX rings, contending on `tqp->ack_lock` inside `ring_work()` and causing AMD NHI RX FIFO overruns (`hw_flags=0xb/0xf`, `crc=1`, `overrun=1`) exclusively on whichever cable was passed to `ib_write_bw -d`, while the secondary cable reports `0` lost frames.
- **Distinguish driver vs. bad cable (without unplugging)**: Re-run `ib_write_bw -b` using the *other* cable's `usb4_rdma*` pair as `-d`. If `rx_lost_frames` moves to the newly chosen primary cable while the previously failing cable drops to `0`, both physical cables are healthy and the drops are caused by this driver bottleneck.
- **Fix (both nodes)**: Apply patch [`0008-donnerkeule-spread-control-paths-and-repost-ctrl-rx.patch`](tools/usb4-rdma/patches/0008-donnerkeule-spread-control-paths-and-repost-ctrl-rx.patch) (spreads QP control frames across sibling cables, drops `tqp->ack_lock` before `tbv_cancel_send_ctx_packets()`, and reposts small control RX descriptors before invoking `tbv_ibdev_rx_frame()`), sync to `node0`, and live-reload DKMS:
  ```bash
  cd tools/usb4-rdma && ./usb4_rdma_ctl.sh build && ./usb4_rdma_ctl.sh sync-node0
  sudo ./usb4_rdma_ctl.sh update-ibverbs node1
  ssh -t node0-lan "sudo $(pwd)/usb4_rdma_ctl.sh update-ibverbs node0"
  ```

### 4. Cluster Stops When Closing the Last SSH Session
With `SPAWN_UNIT=1`, ranks run inside `user@<uid>.service`, which exits on logout unless lingering is enabled.
- **Fix (both nodes)**: `sudo loginctl enable-linger "$USER"` (verify `Linger=yes` via `loginctl show-user "$USER" -p Linger`).

### 5. Random 2–5 s Inference Stalls (`kcompactd` / KFD `userptr` Eviction)
With ~111 GiB pinned in GPU GTT, Ubuntu's default proactive compaction and THP defrag trigger `amdgpu_amdkfd_restore_userptr_worker` queue evictions.
- **Fix (both nodes, live & persistent)**:
  ```bash
  sudo tee /etc/sysctl.d/99-strixfold-mm.conf >/dev/null <<'EOF'
  vm.compaction_proactiveness = 0
  vm.watermark_boost_factor = 0
  vm.swappiness = 1
  EOF
  sudo sysctl --system >/dev/null
  echo never | sudo tee /sys/kernel/mm/transparent_hugepage/defrag >/dev/null
  echo "w /sys/kernel/mm/transparent_hugepage/defrag - - - - never" | sudo tee /etc/tmpfiles.d/strixfold-thp.conf >/dev/null
  ```

---

## 6. Documentation

- **Setup & Operations**: [`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md) · [`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md) · [`docs/SERVER-OPTIONS.md`](docs/SERVER-OPTIONS.md) · [`docs/UNCENSORED.md`](docs/UNCENSORED.md) · [`docs/VISION-STREAMING-AND-PI-AGENT.md`](docs/VISION-STREAMING-AND-PI-AGENT.md)
- **Architecture & Benchmarks**: [`docs/ARCHITECTURE-AND-TOOLING.md`](docs/ARCHITECTURE-AND-TOOLING.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- **API, Hardware & Tuning**: [`docs/api.md`](docs/api.md) · [`docs/AGENTS.md`](docs/AGENTS.md) · [`docs/HARDWARE.md`](docs/HARDWARE.md) · [`docs/TUNING.md`](docs/TUNING.md)

---

## Appendix: `gfx1151` (RDNA 3.5) Silicon Errata & Impact on StrixFold

### RDNA 3 / 3.5 FP Dot2 & WMMA One's-Complement Negation (`ROCm/TheRock#10702`)

On AMD RDNA 3 / RDNA 3.5 GPUs (including Strix Halo / Radeon 8060S `gfx1151`; fixed in RDNA 4 `gfx120x`), AMD confirmed in [`ROCm/TheRock#10702`](https://github.com/ROCm/TheRock/issues/10702) an undocumented hardware characteristic in the FP dot-product / WMMA pair-adder: negative products are negated via one's-complement bit inversion **without adding `+1`**. When a negative product — including `-0.0` produced by `(+0.0) × (-x)` — is paired in `(2i, 2i+1)` with a non-zero term, the result loses **1 ULP** at the aligned FP32 mantissa LSB. In engines such as `llama.cpp` that leave stale negative values in masked/freed KV-cache slots or use FP16-accumulated WMMA (`v_wmma_f16_16x16x16_f16`), this can cause cross-request non-determinism and logit drift.

**Direct hardware verification on this cluster (`AMD Radeon 8060S / gfx1151`, ROCm 10.1):**

| Test Case | Exact | `v_dot2acc_f32_f16` | `wmma_f16_f16` | `wmma_f32_f16` | `wmma_f32_bf16` | `wmma_i32_i8` (FITQ 2.0 Core) |
|---|---:|---|---|---|---|---|
| `0 + 1*1 + 0*(+0.0)` (control) | `1.0` | `1` (OK) | `1` (OK) | `1` (OK) | `1` (OK) | `1` (OK) |
| `0 + 1*1 + 0*(-0.0)` (`#10702`) | `1.0` | `0.99999994` (`-2^-24`) | `1` *(FP16 round)* | `0.99999994` (`-2^-24`) | `0.99999994` (`-2^-24`) | `1` (OK) |
| `0 + 3*5 + (-3)*5` (`#10702`) | `0.0` | `-4.768e-07` (`-2^-21`) | `-4.768e-07` (`-2^-21`) | `-4.768e-07` (`-2^-21`) | `-4.768e-07` (`-2^-21`) | `0` (OK) |
| `1 + 3*5 + 3*(-5)` (`#10702`) | `1.0` | `0.99999952` (`-2^-21`) | `1` *(FP16 round)* | `0.99999952` (`-2^-21`) | `0.99999952` (`-2^-21`) | `1` (OK) |
| `3 + (-3)*1` | `0.0` | `-1.192e-07` (`-2^-23`) | `-1.192e-07` (`-2^-23`) | `-1.192e-07` (`-2^-23`) | `-1.192e-07` (`-2^-23`) | `0` (OK) |
| `1*1 + 15*(+0 * -1)` *(stale KV)* | `1.0` | n/a | `1` | `0.99999994` (`-2^-24`) | `0.99999994` (`-2^-24`) | `1` (OK) |
| `1*1 + 15*(+0 * +0)` *(cleared KV)* | `1.0` | n/a | `1` (OK) | **`1` (OK)** | **`1` (OK)** | `1` (OK) |

**StrixFold (Pure FITQ 2.0) Impact Assessment — Safe by Construction:**
1. **Main Linear & MoE (`>95%` of compute) — Completely Immune**: `fitq2_linear.hip`, `fitq2_moe.hip`, and the INT4 indexer (`aux_index.hip`) use exact two's-complement integer WMMA (`v_wmma_i32_16x16x16_iu8` / `iu4`), and decode uses `v_dot4_i32_i8` / FP32 FMA (`0`-bit error across all cases).
2. **No FP16-Accumulated WMMA or `v_dot2_f32_f16`**: Zero call sites in the codebase; all FP WMMA kernels accumulate in FP32.
3. **Stale KV-Cache `-0.0` Contamination Already Prevented**: `aux_attn.hip` (`stage()`), `vision.hip`, `dense.hip`, `aux_gate.hip`, and `aux_markov.hip` explicitly zero-fill (`+0.0`) all invalid/masked KV slots and out-of-bounds tile padding before WMMA, matching AMD's recommended workaround and eliminating cache-reuse drift.
4. **Residual FP32 BF16-WMMA Note**: `v_wmma_f32_16x16x16_bf16` shares the same internal FP32 one's-complement pair-adder, so active negative products in `aux_attn.hip` / `dense.hip` / `aux_gate.hip` / `vision.hip` can retain a deterministic `~1 ULP` (`~2^-24`) FP32 residual before BF16 (`2^-7`) rounding (`aux_markov.hip` is the sole `v_wmma_f32_16x16x16_f16` kernel and is MTP-draft-only, 100% verified by the exact target model). Output remains 100% deterministic with no practical serving quality impact; keep this in mind only if comparing raw FP32 intermediate tensors bit-for-bit against CUDA or RDNA 4.

---

## Credits & License

- **Base & Quantization**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT) · [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) · [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) · [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
- **USB4-over-RDMA**: [`gufo-org/donnerkeule`](https://github.com/gufo-org/donnerkeule) · [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs)
- **Upstream**: [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) · [ashhart/TensorFold](https://github.com/ashhart/TensorFold)
- License: [LICENSE](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
