# StrixFoldQ — Pure FITQ 2.0

Native AMD HIP (`gfx1151`) **Pure FITQ 2.0 (`3.25 bpw`)** inference engine for **`DeepSeek-V4.1-Flash-1214`** across **two 128 GB AMD Strix Halo boxes** connected over Dual 40 Gbps USB4.

---

## 1. Purpose

StrixFoldQ runs the full **DeepSeek-V4.1-Flash-1214** model (including 3-layer **DSpark MTP** speculative decoding, **Engram** NVMe memory, and multimodal **W8A8 Vision**) on a pair of consumer 128 GB Strix Halo mini-PCs with:

- **100% Native HIP execution (`228` kernels, `0` register spills, `0` active Triton launches, `0` active FP8 weight kernels)**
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

~/llm.sh start 524k --fitq2             # Stock Pure FITQ 2.0 (3.25 bpw)
~/llm.sh start 524k --fitq2-unbound     # Unbound v2 sidecar (in-place patch)
~/llm.sh test                           # Verify live streaming API response
~/cluster_power.sh off                  # Flush prefix cache & safely power off both boxes
```

---

## 4. Benchmarks

Measured on **2 × Beelink GTR9 Pro** (`gfx1151`, 128 GB LPDDR5X UMA × 2, **120W quiet mode**, 80G USB4-over-RDMA, Linux 7.0 `kho=off`, ROCm 10.1 / HIP 7.16) running **DeepSeek-V4.1-Flash-1214 Pure FITQ 2.0 (`3.25 bpw`) + `fq2`/`fq4` DSpark MTP** (`deploy 4c8985dc07a1`, `524K ctx / 1M KV pool / 4 streams`, `PREFILL_CHUNK=8192`, `INDEX_APPROX=3`, `GRAPHS=1`, `L2_PREFETCH=1`, `MOE_PREFILL_BF16=1`, `DECODE_FP16_GATHER=draft`, `ATTN_SPLITS_PAR4=draft`, `1.0 GiB` RAM + `64 GiB` NVMe prefix cache, W8A8 Vision ON, Unbound v2 sidecar ON).

- **Methodology**: Streaming SSE (`stream=true`); `Cold Prefill = prompt_tokens / TTFT` with unique session prefix (`cached_tokens = 0`); `Decode = (completion_tokens - 1) / (t_last - t_first)`. Every AR (`draft=false`) vs MTP (`draft=true`) pair verified **13/13 bit-exact SHA-256 token parity** (`0` eager graph fallbacks).

### Cold Prefill & Context-Depth Scaling (`2K → 386K`, `cached_tokens = 0`, 120W)

Real repository source code context + Python coding task (`tg200`, `temperature=0`):

| Depth | Prompt tok | Cold TTFT | Cold Prefill | Warm KV-Hit TTFT | Decode AR (`draft=off`) | Decode MTP (`draft=on`) | MTP Acc. (`tok/rnd`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2K** | `2,013` | `1.39 s` | **`1,452.2 tok/s`** | `1.31 s` *(0 hit)* | `32.25 tok/s` | **`74.25 tok/s`** | `78.1%` (`4.08`) |
| **4K** | `3,931` | `2.33 s` | **`1,685.9 tok/s`** | `1.30 s` *(2K hit)* | `32.53 tok/s` | **`80.17 tok/s`** | `82.1%` (`4.65`) |
| **8K** | `7,393` | `3.91 s` | **`1,888.8 tok/s`** | `1.03 s` *(6K hit)* | `32.23 tok/s` | **`84.58 tok/s`** | `85.2%` (`4.55`) |
| **16K** | `14,240` | `6.72 s` | **`2,118.2 tok/s`** | `1.26 s` *(12K hit)* | `31.96 tok/s` | **`73.24 tok/s`** | `79.4%` (`4.08`) |
| **32K** | `31,321` | `13.91 s` | **`2,252.1 tok/s`** | **`0.77 s`** *(30K hit)* | `32.39 tok/s` | **`74.96 tok/s`** | `82.5%` (`4.17`) |
| **64K** | `65,037` | `28.87 s` | **`2,252.5 tok/s`** | `1.13 s` *(62K hit)* | `31.62 tok/s` | **`78.42 tok/s`** | `80.7%` (`4.17`) |
| **128K** | `127,949` | `56.49 s` | **`2,264.9 tok/s`** | **`0.97 s`** *(124K hit)* | `31.84 tok/s` | **`70.88 tok/s`** | `77.2%` (`4.00`) |
| **386K** | `395,227` | `178.36 s` | **`2,215.8 tok/s`** | **`1.52 s`** *(384K hit)* | `31.79 tok/s` | **`71.42 tok/s`** | `76.4%` (`4.00`) |

> On identical controlled A/B prompts (`409363317` → `4c8985dc0`, **10/10 0-bit SHA exact**), Waves 4–6B improve 1S decode by **`+1.94% to +5.49%`** (`AR 31.3–31.5 → 32.0–32.2`, `MTP +3.9%–+5.5%`) and Par4 decode by **`+3.05% to +5.73%`** (`93.39 → 98.74 tok/s`). With `140W` boost (`thermal_ctl.sh boost-140w`), Cold Prefill reaches **`2,456–2,504 tok/s`** (`19K–48K`).

### Domain-Specific 1-Stream Decode (AR vs. MTP, `0K`, 120W)

| Workload | Sampling | Output tok | AR (`draft=off`) | MTP (`draft=on`) | Speedup | MTP Acc. (`tok/rnd`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Code** *(Python LRU Cache)* | `T=0` | `320` | `32.12 tok/s` | **`90.57 tok/s`** | **`2.82×`** | `90.2%` (`5.33`) |
| **Korean Reasoning** *(Thinking ON)* | `T=0`, `effort=high` | `600` | `32.22 tok/s` | **`52.65 tok/s`** | **`1.63×`** | `59.0%` (`2.56`) |
| **Korean Prose (한국어 산문)** | `T=0` | `320` | `31.88 tok/s` | **`49.27 tok/s`** | **`1.55×`** | `66.3%` (`2.08`) |
| **Korean Prose (한국어 산문)** | `T=0.6`, `p=0.95` | `320` | `32.16 tok/s` | **`47.25 tok/s`** | **`1.47×`** | `63.4%` (`1.96`) |
| **English Prose** *(Tech Essay)* | `T=0` | `320` | `31.85 tok/s` | **`49.81 tok/s`** | **`1.56×`** | `60.8%` (`2.41`) |

### Concurrency Scaling (`c=1, 2, 4`, MTP ON, `256 tok/stream`, `T=0`, 120W)

| Concurrency | Per-Stream Avg | Aggregate Decode (Wall) | Sum of Streams | Burst (`tot/wall`) | MTP Acc. (`tok/rnd`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`c=1` (Code)** | **`90.41 tok/s`** | **`90.41 tok/s`** | `90.41 tok/s` | `85.61 tok/s` | `90.0%` (`5.33`) |
| **`c=2` (Code)** | **`59.03 tok/s`** | **`99.58 tok/s`** | `118.06 tok/s` | `96.68 tok/s` | `92.3%` (`4.38`) |
| **`c=4` (Code)** | **`34.52 tok/s`** | **`107.73 tok/s`** | `138.07 tok/s` | `105.99 tok/s` | `83.3%` (`3.47`) |
| **`c=4` (Mixed Code/EN/KO)** | **`30.80 tok/s`** | **`90.48 tok/s`** | `123.18 tok/s` | `89.45 tok/s` | `80.7%` (`2.49`) |

### Memory Footprint & Execution Profile

| Metric | Measured Value | Details |
| --- | ---: | --- |
| **Weights Loaded / Node** | **`108.08 GiB`** | `rank0` & `rank1` (`int8row` embed + FITQ 2.0 main & `fq2`/`fq4` MTP) |
| **Unbound v2 Sidecar (`5.03 GiB`/node)** | **`0 MiB`** extra VRAM | `568/568` entries patched in-place at load time, `0` warnings |
| **Free UMA RAM (`NonCmaAvail`)** | **`5.44 / 5.38 GiB`** *(init)* · **`3.32 / 3.13 GiB`** *(post-386K)* | `node0 / node1` with `1M` KV pool, W8A8 Vision (`636 MiB`), Engram (`512/768 MiB` row cache + `732.4 MiB` pinned scales; `76.9%`/`60.1%` cache hit), **`VmSwap = 0 kB`** on both nodes (post-`647K` cold tokens) |
| **Kernel Execution Profile** | **`228`** native HIP kernels · **`0`** spills | **`0`** active Triton launches, **`0`** active FP8 launches, **`0`** `isa-lint`, **`0`** runtime warnings |

> Full profiling logs, kernel breakdown, and detailed benchmarks: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## 5. Troubleshooting

### 1. Linux 7.0+ Missing ~13.3 GiB RAM (`CmaFree`)
Linux 7.0 enables Kexec Handover (`KHO`), reserving ~13.3 GiB of CMA memory per node that AMDGPU GTT cannot allocate.
- **Fix (both nodes)**: Add `kho=off` to `GRUB_CMDLINE_LINUX_DEFAULT`, run `sudo update-grub && sudo reboot`, and verify `CmaFree: 0 kB` in `/proc/meminfo`.

### 2. USB4 40 Gbps Cable Not Linking, Downshifting to 20 Gbps, or Dropping Frames
Marginal USB4 cables (or uncertified/incompatible **Thunderbolt 5 80G/120G** cables whose USB PD 3.1 Gen 4 eMarker confuses USB4 v1 / Parade `PS8833` retimers) may fail to enumerate on cold boot (`link=none`), train at `10.0 Gb/s × 2` (`20 Gbps`), miss retimer `2.2`, or drop frames under sustained bidirectional traffic.
- **Check**: Run `./tools/dsv41-hip/usb4_cable_test.sh node0-lan 10.42.0.1` and confirm both rails (`0-2`, `1-2`) stay at `20.0 Gb/s × 2` with `0` lost frames.
- **Fix**: Flip one end of the suspect USB-C connector 180° first (retimer/pin-pair asymmetry can cause `20 Gbps` fallback or `crc` drops in one orientation) and re-test; if still failing, prefer short (**0.3–0.8 m**) USB-IF / Intel **USB4 40G or TB4 certified passive** cables rather than TB5 cables (Strix Halo hardware is capped at 40 Gbps USB4 v1 per port).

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

## Credits & License

- **Base & Quantization**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT) · [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) · [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) · [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
- **USB4-over-RDMA**: [`gufo-org/donnerkeule`](https://github.com/gufo-org/donnerkeule) · [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs)
- **Upstream**: [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) · [ashhart/TensorFold](https://github.com/ashhart/TensorFold)
- License: [LICENSE](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
