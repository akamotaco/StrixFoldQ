# StrixFoldQ — Pure FITQ 2.0 (`feat/dsv41-fitq2`)

Native AMD HIP (`gfx1151`) **Pure FITQ 2.0 (`3.25 bpw`)** inference engine for **`DeepSeek-V4.1-Flash-1214`** across **two 128 GB AMD Strix Halo boxes** connected over Dual 40 Gbps USB4.

---

## 1. Purpose

StrixFoldQ runs the full **DeepSeek-V4.1-Flash-1214** model (including 3-layer **DSpark MTP** speculative decoding, **Engram** NVMe memory, and multimodal **W8A8 Vision**) on a pair of consumer 128 GB Strix Halo mini-PCs with:

- **100% Native HIP execution (`202` kernels, `0` register spills, `0` active Triton launches, `0` active FP8 weight kernels)**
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
git clone -b feat/dsv41-fitq2 https://github.com/akamotaco/StrixFoldQ.git ~/ai/StrixFold && cd ~/ai/StrixFold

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

Measured on **2 × Beelink GTR9 Pro** (`gfx1151`, 128 GB × 2, 80G USB4-over-RDMA, Linux 7.0 `kho=off`, ROCm 10.1 / HIP 7.16, `524K ctx / 1M pool / 4 streams`, `GRAPHS=1`, `L2_PREFETCH=1`, `PREFILL_CHUNK=8192`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, `PROMPT_CACHE_GIB=1.0`, `PROMPT_DISK_GIB=64`, Vision `text_image` ON, DSpark MTP enabled):

| Workload / Metric | Measured Result | Conditions |
| --- | ---: | --- |
| **Cold Prefill (120W)** | **`2,318.7`** (`9K`) · **`2,353.0`** (`19.4K`) · **`2,380.2 tok/s`** (`48.2K`) | `cached=0`, `PREFILL_CHUNK=8192`, `INDEX_APPROX=3` |
| **Cold Prefill (140W boost)** | **`2,456.1`** (`19.4K`) · **`2,503.5 tok/s`** (`48.2K`) | `thermal_ctl.sh boost-140w` |
| **1-Stream Decode (120W, MTP)** | **`71.8 – 72.8 tok/s`** (general) · **`86.7 tok/s`** (code) | `temperature=0`, DSpark MTP `fq2`+`fq4` |
| **4-Stream Parallel Decode (`Par4`, 120W)** | **`83.3 tok/s`** aggregate | 4 concurrent streams (`384 tok` in `4.608 s`) |
| **Warm Prefix Cache Hit (`14.4K`)** | **`1.24 s`** TTFT | `85.3%` cached (`1.0 GiB` RAM + `64 GiB` NVMe) |
| **Weights Loaded / Node** | **`108.09 GiB`** | `rank0` & `rank1` (`int8row` embed + FITQ 2.0 main & MTP) |
| **Free Host/UMA Memory After Init** | **`5.9–6.0 GiB`** (`node0`) / **`5.3 GiB`** (`node1`) | `NonCmaAvail` with `1M` KV pool, Vision (`636 MiB`), Engram (`384/512 MiB` row cache), `0` warnings |
| **Unbound v2 Sidecar (`5.03 GiB`/node)** | **`0 MiB`** extra VRAM · `568/568` entries applied | In-place patch at load time, `0` warnings |
| **Kernel Execution Profile** | **`202`** native HIP kernels · **`0`** spills | **`0`** active Triton launches, **`0`** active FP8 launches |

> Full profiling logs, kernel breakdown, and detailed benchmarks: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/FITQ2-ENGINEERING-REPORT.md`](docs/FITQ2-ENGINEERING-REPORT.md).

---

## 5. Troubleshooting

### 1. Linux 7.0+ Missing ~13.3 GiB RAM (`CmaFree`)
Linux 7.0 enables Kexec Handover (`KHO`), reserving ~13.3 GiB of CMA memory per node that AMDGPU GTT cannot allocate.
- **Fix (both nodes)**: Add `kho=off` to `GRUB_CMDLINE_LINUX_DEFAULT`, run `sudo update-grub && sudo reboot`, and verify `CmaFree: 0 kB` in `/proc/meminfo`.

### 2. USB4 40 Gbps Cable Downshifting to 20 Gbps or Dropping Frames
Marginal USB4 cables may train at `10.0 Gb/s × 2` (`20 Gbps`) or drop frames under sustained bidirectional traffic.
- **Check**: Run `./tools/dsv41-hip/usb4_cable_test.sh node0-lan 10.42.0.1` and confirm both rails stay at `20.0 Gb/s × 2` with `0` lost frames.
- **Fix**: Flip one end of the suspect USB-C connector 180° first (retimer/pin-pair asymmetry can cause `crc` drops in one orientation) and re-test; if still failing, replace with a short (0.3–0.8 m) USB-IF / TB4 certified passive 40G/80G cable.

### 3. Cluster Stops When Closing the Last SSH Session
With `SPAWN_UNIT=1`, ranks run inside `user@<uid>.service`, which exits on logout unless lingering is enabled.
- **Fix (both nodes)**: `sudo loginctl enable-linger "$USER"` (verify `Linger=yes` via `loginctl show-user "$USER" -p Linger`).

### 4. Random 2–5 s Inference Stalls (`kcompactd` / KFD `userptr` Eviction)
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
- **Pure FITQ 2.0 Engineering & Audits**: [`docs/FITQ2-ENGINEERING-REPORT.md`](docs/FITQ2-ENGINEERING-REPORT.md) · [`docs/FITQ2-AUDIT-AND-OPTIMIZATION.md`](docs/FITQ2-AUDIT-AND-OPTIMIZATION.md) · [`docs/FITQ2-OPTIMIZATION-ANALYSIS.md`](docs/FITQ2-OPTIMIZATION-ANALYSIS.md)
- **API, Hardware & Tuning**: [`docs/api.md`](docs/api.md) · [`docs/AGENTS.md`](docs/AGENTS.md) · [`docs/HARDWARE.md`](docs/HARDWARE.md) · [`docs/TUNING.md`](docs/TUNING.md)

---

## Credits & License

- **Base & Quantization**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT) · [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) · [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) · [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
- **USB4-over-RDMA**: [`gufo-org/donnerkeule`](https://github.com/gufo-org/donnerkeule) · [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs)
- **Upstream**: [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) · [ashhart/TensorFold](https://github.com/ashhart/TensorFold)
- License: [LICENSE](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
