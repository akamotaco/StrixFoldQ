# StrixFoldQ — Pure FITQ 2.0 Edition (`feat/dsv41-fitq2`)

**Pure FITQ 2.0 (`3.25 bpw`)** DeepSeek-V4.1-Flash-1214 inference engine for **two AMD Strix Halo (`gfx1151`) boxes** connected over dual 40 Gbps USB4 — featuring native `TP=2` Block-128 Mixed-Code FITQ 2.0 (`fq0p75..fq4` routed MoE, `fq3p5..plain8` dense/attention/head) HIP kernels, **FITQ 2.0 `fq2` DSpark MTP speculative decoding** (`-1.97 GiB/node`, `-10.5% ~ -13.6%` drafter latency), multimodal Vision (`636 MiB` W8A8), `1M` KV pool + `1.0 GiB` RAM & `64 GiB` NVMe prefix cache (`sf-disk`), interrupt-driven short-request cut-in, and zero-overhead Pure FITQ 2.0 Unbound v2 sidecar support.

> This branch (`feat/dsv41-fitq2`) is the **Pure FITQ 2.0** line of [`akamotaco/StrixFoldQ`](https://github.com/akamotaco/StrixFoldQ) (forked from [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold) / [TensorFold](https://github.com/ashhart/TensorFold)). Legacy FITQ 1.0 (`3.0 bpw`) and FITQ 1.5 Pro (`1.0+2.0` hybrid) are preserved on branches `fitq-1.0` and `fitq-1.5`.

---

## Models Used (Zero FITQ 1.0 Required)

| Role | Hugging Face Repository | Format & Notes |
| --- | --- | --- |
| **Base Model (Required)** | [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) | Sharded Pure FITQ 2.0 `3.25 bpw` checkpoint (`model-00001..00055` + Engram tables `00064..00065`; skip `00056..00063` when using the companion pack below, saving 27 GiB). |
| **StrixFold Companion Pack (Required for MTP/Vision; Optional Unbound v2)** | [`akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold) | Compact **5.0 GiB** Stock pack (**`mtp_fq2/rank{0,1}of2-mtp-full-fq2.bin`** `2.05 GiB × 2` + **`vision/vision.safetensors`** `0.90 GiB` + `gate_bias_vl.safetensors`) plus optional **10.1 GiB** Pure FITQ 2.0 **`unbound_v2/rank{0,1}of2-fitq2-325-unbound.bin`** (`5.03 GiB × 2`). Lets Strix Halo-only users build from scratch without an NVIDIA GPU or legacy FITQ 1.0. |
| **Uncensored Source (Reference)** | [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) | Source overlay used by [`tools/dsv41-hip/build_fitq2_unbound_sidecar.py`](tools/dsv41-hip/build_fitq2_unbound_sidecar.py) (`0.00%` speed loss, `0 MiB` extra VRAM). |

```bash
# 1) Download base FITQ 2.0 3.25bpw shards (skipping unused BF16 MTP & packed Vision shards 56..63)
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --local-dir ~/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --exclude "model-00056-*" "model-00057-*" "model-00058-*" "model-00059-*" \
              "model-00060-*" "model-00061-*" "model-00062-*" "model-00063-*"

# 2) Download StrixFold Companion Pack (MTP fq2 + Vision + optional Unbound v2)
hf download akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold \
    --local-dir ~/models/fitq2-325-companion
(cd ~/models/fitq2-325-companion && sha256sum -c SHA256SUMS)
```

---

## Verified Performance Summary (Pure FITQ 2.0 `3.25 bpw`)

Measured on **2 × Beelink GTR9 Pro** (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X × 2, 80G USB4-over-RDMA, ROCm 10.1 / HIP 7.16, Linux 7.0 `kho=off`, Zig 0.17.0, **`deploy c53018006eff`** / **`kit f83f8b78787d`**): `524K ctx / 1M pool / 4 streams`, `PROMPT_CACHE_GIB=1.0`, `PROMPT_DISK_GIB=64`, `PREFILL_CHUNK=8192`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, `DECODE_DIRECT=1`, `ENGRAM_PIN_SCALES=1` + `384/512 MiB` row cache, Vision `text_image` enabled, and **FITQ 2.0 `fq2` DSpark MTP**.

### Core Throughput, Latency & Memory

| Workload / Metric | Measured Result | Notes |
| --- | ---: | --- |
| **Cold Prefill (`19.4K` / `48.2K`, 120W)** | **`2,353.0`** / **`2,380.2 tok/s`** | `cached=0`, `INDEX_APPROX=3`, `PREFILL_CHUNK=8192` |
| **Cold Prefill (`19.4K` / `48.2K`, 140W boost)** | **`2,456.1`** / **`2,503.5 tok/s`** | `+4.4% ~ +5.2%` via `thermal_ctl.sh boost-140w` |
| **1-Stream Decode (`code` / 3-prompt avg, MTP `fq2`)** | **`86.69`** / **`62.64 tok/s`** | Acceptance **`75.18%`**, drafter **`5.05 ms/pass`** (`-10.5%` vs `Q4_0`), 8/8 0-bit `token_sha` match |
| **4-Stream Parallel Decode (`Par4`, MTP `fq2`)** | **`~90 tok/s` agg** | Acceptance **`77.97%`**, drafter **`8.00 ms/pass`** (`-13.6%` vs `Q4_0`), 8/8 0-bit `token_sha` match |
| **Warm Prefix Cache Hit (`14.4K`, Turn 1 → Turn 2)** | **`6.88 s → 1.24 s`** (**`5.5×`**) | `cached=12,288 / 14,414 (85.3%)` (`1.0 GiB` RAM + `64 GiB` NVMe) |
| **Weights / Node (`rank0` & `rank1`)** | **`108.25 GiB`** (`-1.97 GiB` vs `Q4_0` MTP) | Includes `int8row` embed (`-631 MiB`), Pure FITQ 2.0 `3.25 bpw` main + `fq2` MTP |
| **Live `MemAvailable` (`node0` / `node1`)** | **`4.3 GiB` / `4.6 GiB`** | With `POOL=1M`, `PROMPT_CACHE_GIB=1.0`, Vision (`636 MiB`), Engram (`384/512 MiB`, `0` clamp warnings) |
| **Unbound v2 Sidecar (`5.03 GiB`/node)** | **`0.00%` speed loss · `0 MiB` extra VRAM** | `568/568` in-place patches (`patch_offs/patch_lens/patch_data`), `0` warnings |
| **Native HIP Kernels** | **193 / 193 kernels · `0` register spills** | `0` unreviewed FP16 mixed-FMA (`isa-lint` clean) |

> Full historical benchmark progressions (`2K` → `510K`, FITQ 1.0 vs. 1.5 Pro, Vision W8A8 breakdown, TCP vs. RDMA) are archived in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

---

## Quickstart: Bare Boxes to First Chat (5 Steps)

Full copy-paste walkthroughs: [`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md) and [`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md).

1. **OS & Kernel Prep (both `node0` & `node1`)**:
   - Install ROCm 10.x + 124 GiB GTT kernel options (`amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856`). On Linux 7.0+, **add `kho=off`** to recover ~13.3 GiB/node.
   - Enable `systemd` Linger on **both** boxes so closing SSH never stops the cluster:
     ```bash
     sudo loginctl enable-linger "$USER"
     ```
   - Disable proactive memory compaction, watermark boost, aggressive swap, and synchronous THP defrag on **both** boxes (`vm.compaction_proactiveness=0`, `vm.watermark_boost_factor=0`, `vm.swappiness=1`, `transparent_hugepage/defrag=never`) to prevent `kcompactd`/`kswapd` from triggering 2–5 s KFD `userptr` GPU queue evictions ([Troubleshooting](#random-25-s-inference-freezes--rdma-proxy-exchange--after-2xxx-ms-warnings-kcompactd--kfd-userptr-eviction)).
2. **Link the Two Boxes**:
   - Connect **2 × certified 40 Gbps USB4 cables** and configure passwordless SSH (`node0` & `node0-lan`) from `node1` ([`GETTING-STARTED.md §3`](docs/GETTING-STARTED.md#3-link-the-two-boxes)).
   - *(Optional, max speed)*: Add a direct 10GbE Ethernet cable (`10.42.0.1` ↔ `10.42.0.2`) and install [`tools/usb4-rdma/`](tools/usb4-rdma/README.md) (`./usb4_rdma_ctl.sh build && sync-node0 && install`). Validate 40G+40G & 0 lost frames with [`tools/dsv41-hip/usb4_cable_test.sh`](tools/dsv41-hip/usb4_cable_test.sh).
3. **Clone, Build & Prepare Pure FITQ 2.0 Inputs (`node1`)**:
   ```bash
   git clone -b feat/dsv41-fitq2 https://github.com/akamotaco/StrixFoldQ.git ~/ai/StrixFold && cd ~/ai/StrixFold
   # Build Triton AOT kit once (if ~/tfp/tri/kit/gfx1151 does not exist yet):
   (cd tools/dsv41-hip/tri && ~/venvs/triton/bin/python aot_build.py \
     ../../../zig/src/families/dsv41/fixtures/launches.json ~/tfp/tri/kit/gfx1151 \
     --extra ../../../zig/src/families/dsv41/fixtures/derived_launches.json --jobs 8)
   tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Doptimize=ReleaseFast

   # Build TP=2 Pure FITQ 2.0 rank caches + Engram metadata directly (zero FITQ 1.0 needed!):
   python3 tools/dsv41-hip/build_fitq2_cache.py \
     --in-dir ~/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
     --out-rank0 ~/models/tf-port/fitq2-325/rank0/rank-cache/rank0of2-fitq2-325.bin \
     --out-rank1 ~/models/tf-port/fitq2-325/rank1/rank-cache/rank1of2-fitq2-325.bin \
     --mtp-rank0 ~/models/fitq2-325-companion/mtp_fq2/rank0of2-mtp-full-fq2.bin \
     --mtp-rank1 ~/models/fitq2-325-companion/mtp_fq2/rank1of2-mtp-full-fq2.bin \
     --write-engram-json ~/models/tf-port/fitq2-325/engram/engram_fitq.json
   ```
   Copy `vision/*` from the companion pack into `~/models/tf-port/fitq2-325/vision/` (and `gate_bias_vl.safetensors` into `$DS_KIT/vision/`), optionally place `unbound_v2/rank{0,1}of2-fitq2-325-unbound.bin` into `$BUNDLE/sidecars/` ([`docs/UNCENSORED.md`](docs/UNCENSORED.md)), sync `rank0` to `node0`, and deploy (`deploy_rank0.sh`).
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
   ~/llm.sh start 524k --fitq2             # Pure FITQ 2.0 3.25bpw Stock (1M pool, 1.0G RAM + 64G NVMe cache)
   ~/llm.sh start 524k --fitq2-unbound     # Pure FITQ 2.0 3.25bpw Unbound v2 (0% overhead, 0 MiB extra VRAM)
   ~/llm.sh thermal balanced-120w          # Optional quiet linear fan curve (GTR9 Pro: ~2200-2500 RPM)
   ~/llm.sh test                           # Verify API Key + live streaming response
   ~/llm.sh dashboard start                # Optional real-time 2-node web dashboard (:8899)
   ~/cluster_power.sh off                  # Flush sf-disk and power off both boxes safely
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
- **[`docs/SERVER-OPTIONS.md`](docs/SERVER-OPTIONS.md)** — Complete server startup options guide (`llm.sh` CLI flags & `serve.conf` keys, pros/cons & tradeoffs: profiles, `--fitq2`, `--index-approx`, `--thermal`, `--thinking*`, penalties, `--cut-in`, Vision limits — Korean).
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full historical benchmarks (`0K`–`510K` AR/MTP, TCP vs. RDMA `120W`/`140W`) and 80G USB4 topology.
- **[`docs/ARCHITECTURE-AND-TOOLING.md`](docs/ARCHITECTURE-AND-TOOLING.md)** — Launch profiles, FITQ 2.0 HIP kernel architecture (`fitq2_moe`, `fitq2_linear`, `fp8`, `aux`, Engram AIO), and operations tooling reference (`llm.sh`, `relay/`, `tools/monitor/`, `tools/thermal/`).
- **[`docs/POST-9D-OPTIMIZATION-ISSUES.md`](docs/POST-9D-OPTIMIZATION-ISSUES.md)** — Post-Phase 9D Wave 1 & Wave 2 (`OPT-1`–`OPT-10`) profiling, kernel ablations, 0-bit verification, and `524K` stress test log (Korean).
- **[`docs/FITQ-OPTIMIZATION-REPORT.md`](docs/FITQ-OPTIMIZATION-REPORT.md)** — Full Phase 1–9D engineering log & profiling report (Korean, Sections 1–41).
- **[`docs/GETTING-STARTED.md`](docs/GETTING-STARTED.md)** & **[`docs/DEEPSEEK-1214.md`](docs/DEEPSEEK-1214.md)** — End-to-end two-box setup, FITQ bundle preparation, Vision extraction, and proxy install.
- **[`docs/UNCENSORED.md`](docs/UNCENSORED.md)** — Downloading or generating the zero-overhead Pure FITQ 2.0 `3.25 bpw` Unbound v2 sidecar.
- **[`docs/AGENTS.md`](docs/AGENTS.md)**, **[`docs/api.md`](docs/api.md)**, **[`docs/HARDWARE.md`](docs/HARDWARE.md)**, **[`docs/TUNING.md`](docs/TUNING.md)** — Recommended agent sampling, OpenAI/Anthropic API reference, and BIOS/ROCm tuning.

---

## Credits & License

- **Base Model**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT) · **FITQ 2.0**: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) / [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)
- **Companion Pack (MTP `fq2` + Vision + Unbound v2)**: [`akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold)
- **Unbound Source**: [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound)
- **USB4-over-RDMA**: [`gufo-org/donnerkeule`](https://github.com/gufo-org/donnerkeule) ([`STRIX_HALO_BOARDS.md`](https://github.com/gufo-org/donnerkeule/blob/main/docs/STRIX_HALO_BOARDS.md)), forked from [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs)
- **Upstream Engine**: [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold), [ashhart/TensorFold](https://github.com/ashhart/TensorFold), [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold)
- See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
