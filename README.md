# StrixFold (FITQ Edition)

**FITQ-only** DeepSeek-V4.1-Flash-1214 inference engine for **two AMD Strix Halo (`gfx1151`) boxes** connected over dual 40 Gbps USB4 — featuring Pure `TP=2` FITQ `t3`/`t4`/`plain8` HIP kernels, 0-bit lossless FP8/Q4 DSpark speculative decoding, multimodal Vision, 524K–1M context (`sf-disk`), interrupt-driven short-request cut-in, and zero-overhead Unbound v2 support.

> This repository (`akamotaco/StrixFold`) is a **FITQ-only** fork of [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) (originally forked from [TensorFold](https://github.com/ashhart/TensorFold)). All legacy EXL3 paths have been removed.

---

## Models Used

| Role | Hugging Face Repository | Format & Notes |
| --- | --- | --- |
| **Base Model (Required)** | [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) | Standalone `model.fitq` (**439.75 GiB**, SHA-256 `29d25450320eec702b5e39d417ff70cceb3676acf827a3e984d9eb8d7b288dc4`), quantized from `deepseek-ai/DeepSeek-V4.1-Flash-1214`. |
| **Uncensored Sidecar (Optional)** | [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) | `4.25 GiB`/node FITQ Q-bit override via [`make_unbound_override.hip`](tools/dsv41-hip/make_unbound_override.hip): **0.0% speed loss**, **0 MiB extra VRAM**. |

```bash
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw --local-dir ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw
cd ~/ai/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw && sha256sum -c model.fitq.sha256
```

---

## Verified Performance Summary (120W Balanced)

Measured on **2 × Beelink GTR9 Pro** (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X × 2, 80G USB4-over-RDMA, ROCm 10.1 / HIP 7.16, Linux 7.0 `kho=off`, Zig 0.17.0, `wide --unbound` `524K ctx / 2M pool`, **120W Balanced quiet mode**). Cold prefill & memory/link numbers below are from **`deploy d11d7e703de7` / `kit e563e087f993`** (`PREFILL_CHUNK=4096` `2×2048` split-zip, `COLL_SLOT_KIB=51264`); decode, parallel & Vision baseline numbers are from the unchanged decode/ViT path on **`deploy 33beb4fa9993` / `kit ba9143ac7af8`** (`0%` decode regression, 0-bit SHA match):

### Core Throughput & Latency (120W)

| Workload | Throughput / Latency | Verification |
| --- | ---: | --- |
| **Code Decode (`400t` / `128t`, DSpark MTP)** | **`74.12` / `62.22 tok/s`** | `AR==MTP` 0-bit SHA match |
| **Prose / Korean Decode (`300t` / `200t`, MTP)** | **`54.17` / `47.29 tok/s`** | `AR==MTP` 0-bit SHA match |
| **Pure AR Decode (`0K` → `164K`, `draft=off`)** | **`35.80` → `34.88 tok/s`** | `27.9 → 28.7 ms/tok` (**`-2.6%`** at 164K) |
| **2-Stream Parallel (`2 × 200t`, MTP)** | **`78.12 agg` (`105.76 sum`) tok/s** | `400` tokens in `5.12 s` |
| **4-Stream Parallel (`4 × 200t`, MTP)** | **`88.71 agg` (`127.49 sum`) tok/s** | `800` tokens in `9.02 s`, **`4/4` `B4==B1`** 0-bit match |
| **Cold Prefill (`16K`–`140K`, Real Code)** | **`1,922` – `1,973 tok/s`** *(140W: **`2,002` – `2,050`**)* | `4K` split-zip (`2×2048`), **`+9.8%–+10.7%`** vs `2K` (`cached=0`) |
| **Cold Prefill (`59K`, Synthetic Log)** | **`2,054 tok/s`** *(140W: **`2,173 tok/s`**)* | **`+6.0%`** @ 120W / **`+12.2%`** @ 140W (`cached=0`) |
| **Short-Request Cut-In (during `81.5K` Prefill)** | **`2.13 s` TTFT** | Interrupt-driven (`<= 8192t`, `0%` solo overhead) |
| **Vision 32L ViT (`1680×1050` / `1302×1302`)** | **`675.0 ms` / `717.7 ms`** | WMMA v3 (`4.25×` / `4.33×` vs scalar, `cos=0.9997`) |
| **Vision E2E (`1×` Cold / Cache-Hit / `3×` Burst)** | **`1.55 s` / `0.79 s` / `4.01 s` (`1.34 s/img`)** | `1680×1050` PNG, `IMAGE_ROWS_CACHE_MIB=512` |
| **Build, Memory & Link Health** | **`108/108` HIP kernels `0` spills** | Arena `4.65 / 4.71 GiB` (`2×2048` shared scratch), RDMA `51264 KiB` (`host=0`, `rx_lost Δ = 0`) |

### Cold Prefill 4K Split-Zip Scaling (`8K` → `140K`, `d11d7e703de7`, `cached=0`)

| Workload | Prompt Tokens | Baseline `2K` (120W) | **`4K` Split-Zip (120W)** | 120W Gain | **`4K` Split-Zip (140W Boost)** | vs Base 120W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`code_8k`** *(Zig/HIP)* | `8,479` | `1,437.3 tok/s` (`5.90 s`) | **`1,808.3 tok/s`** (`4.69 s`) | **`+25.8%`** | — | — |
| **`code_16k`** *(Zig/HIP)* | `16,482` | `1,775.8 tok/s` (`9.28 s`) | **`1,951.0 tok/s`** (`8.45 s`) | **`+9.9%`** | **`2,016.0 tok/s`** (`8.18 s`) | **`+13.5%`** |
| **`code_32k`** *(Zig/HIP)* | `32,436` | `1,796.5 tok/s` (`18.06 s`) | **`1,973.3 tok/s`** (`16.44 s`) | **`+9.8%`** | **`2,049.9 tok/s`** (`15.82 s`) | **`+14.1%`** |
| **`code_64k`** *(Zig/HIP)* | `67,765` | `1,776.7 tok/s` (`38.14 s`) | **`1,964.3 tok/s`** (`34.50 s`) | **`+10.6%`** | **`2,043.4 tok/s`** (`33.16 s`) | **`+15.0%`** |
| **`code_128k`** *(Zig/HIP)* | `140,019` | `1,736.5 tok/s` (`80.66 s`) | **`1,922.4 tok/s`** (`72.84 s`) | **`+10.7%`** | **`2,002.0 tok/s`** (`69.94 s`) | **`+15.3%`** |
| **`synth_64k`** *(Log)* | `59,020` | `1,937.0 tok/s` (`30.47 s`) | **`2,054.2 tok/s`** (`28.73 s`) | **`+6.0%`** | **`2,172.8 tok/s`** (`27.16 s`) | **`+12.2%`** |

### Context Depth Decode & Warm-Hit Scaling (`0K` → `164K`, `33beb4fa9993`, 120W)

| Context Depth | Prompt Tokens (`cached=0`) | Cold Prefill | Cold TTFT | Warm KV-Hit TTFT | Pure AR (`tg128`) | DSpark MTP (`tg128`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0K`** | `22` | — | `0.13 s` | — | **`35.79 tok/s`** (`27.9 ms`) | **`62.22 tok/s`** *(400t: `74.12`)* |
| **`2K`** | `2,545` | `1,376 tok/s` | `1.85 s` | `0.75 s` | **`34.77 tok/s`** (`28.8 ms`) | **`62.93 tok/s`** |
| **`8K`** | `10,140` | `1,767 tok/s` | `5.74 s` | `1.27 s` | **`34.96 tok/s`** (`28.6 ms`) | **`54.20 tok/s`** |
| **`16K`** | `20,222` | **`1,786 tok/s`** | `11.34 s` | `1.23 s` | **`34.77 tok/s`** (`28.8 ms`) | **`44.18 tok/s`** |
| **`32K`** | `39,863` | `1,775 tok/s` | `22.48 s` | `0.88 s` | **`32.64 tok/s`** (`30.6 ms`) | **`45.51 tok/s`** |
| **`64K`** | `81,517` | `1,757 tok/s` | `46.45 s` | `1.24 s` | **`34.76 tok/s`** (`28.8 ms`) | **`50.15 tok/s`** |
| **`128K+`** | **`163,970`** | **`1,704 tok/s`** | `96.30 s` | **`0.48 s`** | **`34.88 tok/s`** (`28.7 ms`) | **`50.97 tok/s`** |

> Full benchmark details — including `280K`/`510K` ultra-long context stress tests, Vision resolution breakdown, Dual USB4 TCP vs. 80G RDMA comparisons, and optional `140W` GTR9 Pro boost reference numbers — are in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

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
   ~/llm.sh start wide --unbound   # Profiles: 524k (default) | 1m (1M ctx) | wide (3-4 users, 2M pool)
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
3. **Fix**: Isolate port vs. cable one cable at a time and replace any failing cable with a short (0.3–0.8 m) USB-IF / Thunderbolt 4 certified passive 40G/80G cable.

### Cluster Stops When Closing the Last SSH / PuTTY Session (`systemd` Linger)

- **Cause**: With `SPAWN_UNIT=1`, `rank 0` and `rank 1` run under `user@<uid>.service`. If `Linger=no` on either node, closing the last interactive SSH session stops `user@<uid>.service` and brings down the cluster.
- **Fix (permanent across reboots, run on BOTH `node0` and `node1`)**:
  ```bash
  sudo loginctl enable-linger "$USER"
  loginctl show-user "$USER" -p Linger   # expect: Linger=yes
  ```

---

## Documentation & Guides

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
