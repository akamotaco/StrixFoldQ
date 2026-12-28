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

Measured on **2 × Beelink GTR9 Pro** (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X × 2, 80G USB4-over-RDMA, ROCm 10.1 / HIP 7.16, Linux 7.0 `kho=off`, Zig 0.17.0, `wide --fitq15-unbound` `524K ctx / 2M pool / 4 streams`, **120W Balanced quiet mode**) on **`deploy 8aad439ad4dc` / `kit 6d56c3a26721`** (`PREFILL_CHUNK=8192` `2×4096` split-zip, 1-wave zero-copy direct RDMA `coll.direct_*` + pipelined `cq_send` + `IBV_SEND_INLINE` + batched `postRecv`, `DECODE_DIRECT=1`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, `ENGRAM_MLOCK=1` + `ENGRAM_L1_CACHE_PCT=80` + userspace `aio_ring`, `fitq2` `kMaxPass=16` & fused `woa_dec_t4_rot_q_b128` / `rot_in_route_dual` / `combine_add` / `dspark_conf` / `fp8.gemm_wmma_128_add_bf16`, XOR-swizzled FP8 decode & MoE prefill, disjoint Arena scratch aliasing, SIMD Vision CPU `prep`):

### Core Throughput & Latency (120W)

| Workload | Throughput / Latency | Verification |
| --- | ---: | --- |
| **Pure AR Decode (`128t` Code, `draft=off`)** | **`37.47 tok/s`** *(26.7 ms/tok)* | 0-bit SHA match (`dsv41-fitq15-unbound`) |
| **Code Decode (`128t` / `400t` LRU, MTP)** | **`64.75` / `67.59 tok/s`** | `AR==MTP` 0-bit SHA match |
| **Prose / Korean Decode (`256t` / `200t`, MTP)** | **`53.30` / `59.61 tok/s`** | 0-bit SHA match |
| **2-Stream Parallel (`2 × 200t`, MTP)** | **`73.41 agg` (`80.51 sum`) tok/s** | `400` tokens, 0-bit SHA match |
| **4-Stream Parallel (`4 × 200t`, MTP)** | **`94.49 agg` (`120.19 sum`) tok/s** | `800` tokens, **`B4==B1`** 0-bit SHA match |
| **Cold Prefill (`8K+` / `10,573t`, Zig/HIP Code)** | **`2,176.9 tok/s`** *(4.86 s TTFT)* | `cached=0`, 0-bit SHA match |
| **Cold Prefill (`16K+` / `21,507t`, Zig/HIP Code)** | **`2,282.4 – 2,319.4 tok/s`** *(9.27–9.42 s TTFT)* | `cached=0`, 0-bit SHA match |
| **Cold Prefill (`64K+` / `82,435t`, Zig/HIP Code)** | **`2,353.0 – 2,361.5 tok/s`** *(34.91–35.03 s TTFT)* | `cached=0`, 0-bit SHA match |
| **Vision 32L ViT (`1680×1050` PNG, W8A8)** | **`587.4 ms`** GPU + **`26.2 ms`** SIMD `prep` | `636 MiB` on GPU; E2E **`1.39 s` cold / `0.72 s` cache-hit** |
| **Arena VRAM, Memory & Link Health** | **`4.92 GiB used` / `5.00 GiB reserved` / rank** | **`-433 MiB/rank`** Arena (`~7.0 GiB MemAvailable`, `VmSwap = 0 kB`, RDMA `0/0` lost frames, **222/222** native HIP kernels `0` spills) |

> Full historical benchmark progressions (`2K` → `432K` scaling, FITQ 1.0 vs. 1.5 Pro ablations, `280K`/`510K` stress tests, Vision W8A8 breakdown, and TCP vs. RDMA comparisons) are archived in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

---

## Quickstart: Bare Boxes to First Chat (5 Steps)

Full copy-paste walkthroughs: [`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md) and [`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md).

1. **OS & Kernel Prep (both `node0` & `node1`)**:
   - Install ROCm 10.x + 124 GiB GTT kernel options (`amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856`). On Linux 7.0+, **add `kho=off`** to recover ~13.3 GiB/node.
   - Enable `systemd` Linger on **both** boxes so closing SSH never stops the cluster:
     ```bash
     sudo loginctl enable-linger "$USER"
     ```
   - Disable proactive memory compaction, watermark boost, aggressive swap, and synchronous THP defrag on **both** boxes (`vm.compaction_proactiveness=0`, `vm.watermark_boost_factor=0`, `vm.swappiness=1`, `transparent_hugepage/defrag=never`) to prevent `kcompactd`/`kswapd` from triggering 2–5 s `amdgpu_amdkfd_restore_userptr_worker` GPU queue freezes under 110+ GiB pinned GTT ([Troubleshooting](#random-25-s-inference-freezes--rdma-proxy-exchange--after-2xxx-ms-warnings-kcompactd--kfd-userptr-eviction) / [`GETTING-STARTED.md §2c`](docs/GETTING-STARTED.md#2c-beelink-gtr9-pro-ubuntu-2604--linux-70--our-verified-production-stack)).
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

### Random 2–5 s Inference Freezes & `rdma proxy exchange ... after 2xxx ms` Warnings (`kcompactd` / KFD `userptr` Eviction)

- **Symptom**: After extended uptime (especially on `node1` when host dev tools or long-context caches are active), `rank0.log` logs repeated `warning: collectives: rank 0 rdma proxy exchange of gather ... after 2xxx–5xxx ms: done` on both bulk prefill and tiny 122 KiB decode gathers, while `dmesg`/`journalctl -k` on the slow node shows `amdgpu_amdkfd_restore_userptr_worker` / `svm_range_restore_work` hogging CPU and `tf-dsv41-lanes` accumulates hundreds of MiB in `VmSwap` even with `4–5 GiB` of free RAM.
- **Cause**: With `~111 GiB` of unmovable GPU GTT + `mlock` pinned out of `122.7 GiB`, contiguous `order-9` (`2 MiB`) pageblocks drop near zero. Ubuntu's default `vm.compaction_proactiveness=20`, `vm.watermark_boost_factor=15000`, `vm.swappiness=60`, and `transparent_hugepage/defrag=madvise` enter an endless reclaim/compaction loop (100% `compact_fail`), attempting to migrate/swap pages inside AMD KFD `userptr`/`SVM` mappings and firing MMU-notifier GPU queue evictions that freeze the GPU for 2–5 s per stall.
- **Fix (live, no server restart or reboot needed; permanent across reboots — run on BOTH `node0` and `node1`)**:
  ```bash
  sudo tee /etc/sysctl.d/99-strixfold-mm.conf >/dev/null <<'EOF'
  # Strix Halo 110+ GiB pinned GTT: prevent kcompactd/kswapd storm & KFD userptr GPU queue evictions
  vm.compaction_proactiveness = 0
  vm.watermark_boost_factor = 0
  vm.swappiness = 1
  EOF
  sudo sysctl --system >/dev/null
  echo never | sudo tee /sys/kernel/mm/transparent_hugepage/defrag >/dev/null
  sudo tee /etc/tmpfiles.d/strixfold-thp.conf >/dev/null <<'EOF'
  w /sys/kernel/mm/transparent_hugepage/defrag - - - - never
  EOF
  ```

---

## Documentation & Guides

- **[`docs/VISION-STREAMING-AND-PI-AGENT.md`](docs/VISION-STREAMING-AND-PI-AGENT.md)** — Multi-window `img_buf` vision streaming (`>128K` cumulative image tokens with `0 MiB` extra VRAM, 98–99% multi-turn KV cache hit) & `pi agent` settings (`compaction.reserveTokens: 49152`, `models.json`, disabling 64-image FIFO eviction — Korean).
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
