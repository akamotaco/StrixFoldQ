# Benchmarks & Interconnect Scaling (2 × AMD Strix Halo)

Verified measurements on **2 × Beelink GTR9 Pro** (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X each, SMU H2H, ROCm 10.1 / HIP 7.16, Linux 7.0 with `kho=off`, Zig 0.17.0), DeepSeek-V4.1-Flash-1214 FITQ-3.0bpw (`Unbound v2` sidecar, 0.0% speed overhead).

---

## 1. Post-9D Wave 1 + Wave 2 Ultra-Long Context & Stress Benchmarks (`9b647dd18`)

Measured on **`deploy 9b647dd186cf` / `kit 054bce8eb7f9`** (`OPT-1` through `OPT-10`, **80G USB4-over-RDMA + `amd_iommu=off`**, **`120W` Balanced quiet mode**, `wide --unbound` profile: `524K context / 2M KV pool / 4 streams`, `L2_PREFETCH=1`, `temperature=0`, **`cached_tokens = 0`** on every cold prefill, **100% 0-bit SHA parity**, **`rx_lost_frames Δ = 0 / 0`**):

### Ultra-Long Context Scaling (`70K` → `510K` Full Context)

| Workload / Context Depth | Prompt Tokens | Cold `TTFT` | Cold Prefill (`tok/s`) | Warm Decode (`160t`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Short Code Decode (`single_code_160`)** | `19` | `0.132 s` | — | **`75.39 tok/s`** | `0-bit SHA` match (`60a0718fbc4a`) |
| **4-Stream Parallel (`par4_160`)** | `4 × ~20` | — | — | **`93.98 agg tok/s`** | `640` total output tokens in `6.81 s` |
| **`~70K` Cold Prefill** | `69,947` | **`35.63 s`** | **`1,963.2 tok/s`** | — | `+28.9 tok/s` vs Phase 9D baseline (`5ecbb9c08`) |
| **`~140K` Cold Prefill** | `139,940` | **`72.57 s`** | **`1,928.4 tok/s`** | — | `+74.1 tok/s (+4.0%)` vs baseline; `0-bit SHA` (`565339bc4d33`) |
| **`~190K` Real Zig Code Corpus** | `189,654` | **`107.77 s`** | **`1,759.8 tok/s`** | `51.81 tok/s` *(32t)* | High-entropy real source code (`-2.00 s` vs Wave 1); `0-bit SHA` (`a87a2bae307f`) |
| **`~280K` Cold Prefill** | `279,885` | **`153.01 s`** | **`1,829.2 tok/s`** | **`57.82 – 67.43 tok/s`** | **`+80.4 tok/s (+4.6%, -7.1 s)`** vs baseline; `56.1 ms/rnd` warm decode |
| **`~510K` Full-Context Cold & Warm (`OPT-10`)** | **`509,661`** | **`300.80 s`** | **`1,694.4 tok/s`** | **`47.34 tok/s`** | **`99.65%`** KV hit (`507,904t`, warm TTFT `2.05 s`); peak min free RAM **`6.3 / 5.7 GiB`**; `sf-disk` `248` blocks (`138 ms` flush) |

### Wave 1 + Wave 2 Progression (`120W`, `wide --unbound`, `L2_PREFETCH=1`)

| Milestone (Commit) | `~70K` Cold | `~140K` Cold | `189.7K` Real Code | `~280K` Cold | Key Optimizations |
| --- | ---: | ---: | ---: | ---: | --- |
| Phase 9D Baseline (`5ecbb9c08`) | `1,934.3 tok/s` | `1,854.3 tok/s` | — | `1,748.8 tok/s` | Phase 9D baseline |
| Wave 1 (`OPT-1..5, 7`, `91fc7c832`) | `35.81 s (1,953.3)` | `73.49 s (1,904.0)` | `109.77 s (1,727.7)` | `155.62 s (1,798.6)` | 4K Engram slice + asym cache, `aux.index_rows_kt` (`217 VGPR`), fused `aux.topk_pruned` (`3.35×`), native `aux.engram_gate` & `aux.hc_mix_pf`, 0-alloc AIO |
| **Wave 2 (`OPT-6, 8, 9`, `9b647dd18`)** | **`35.63 s (1,963.2)`** | **`72.57 s (1,928.4)`** | **`107.77 s (1,759.8)`** | **`153.01 s (1,829.2)`** | `fp8.hip` FP16-trick + 32KiB XOR `256t` (`+17.5%`), `fitq_linear.hip` `BM=256 BK=64` (`+6.0%`), `fitq_combine` MLP6+NT, `ENGRAM_SHARD=interleaved` opt-in |

### Concurrent Cut-In & Fault-Recovery Stress Test (`OPT-10`)

- **Interrupt-driven short-request cut-in (`<= 8192` new tokens, `1000 ms` slice)** during a `139.9K` cold prefill:
  - Short request 1 fired at `+3.0 s` achieved **`TTFT = 1.45 s`** (vs `74.9 s` queued) and completed cleanly via interleaved slices while `long_128k` finished with exact 0-bit SHA (`565339bc4d33`).
  - Abrupt mid-prefill TCP disconnect (`40K` prompt closed at `1.51 s`) cleaned up with **0 errors / 0 hangs**; follow-up cut-in hit **`TTFT = 1.79 s`**.
  - Immediate post-stress 4-stream parallel decode: **4/4 `HTTP 200 OK` (`73.07 agg tok/s`)**, **0 memory leak** (`node0 6.28 GiB / node1 5.66 GiB`), **`94,477` GPU-staged RDMA collectives with `0` fallbacks and `0` lost frames**.

---

## 2. Phase 9D TCP vs. 80G RDMA (`120W` / `140W` GTR9 Boost) Reference Table

Measured on **Phase 9D (`kit 615eadfdd3ce`)**, production 524K config (same prompts across TCP, RDMA `120W`, and RDMA `140W` GTR9 Boost):

| Metric | **Option 1: Dual USB4 TCP** *(2× USB4 only, 120W)* | **Option 2: 80G USB4-over-RDMA** *(120W Balanced / **`140W` GTR9 Boost**)* | Notes |
| --- | ---: | ---: | --- |
| **Code Decode (`DRAFTS=1`, 400t)** | **83.36 tok/s** | **85.96** / **86.60 tok/s** | `5.2–5.3 tok/round`, 100% deterministic & 0-bit row-invariant |
| **Prose Decode (`DRAFTS=1`, 372t)** | **44.11–44.28 tok/s** | **49.24** / **49.53 tok/s** | Phase 9B–9D RDMA early-done + FP8 multi + RoPE/head fusions + native `rowmm_parts` |
| **Korean Decode (`DRAFTS=1`, 200t)** | **48.72 tok/s** | **54.85** / **55.16 tok/s** | Pure `AR R=1`: **`35.15` (`120W`) / `35.21` (`140W`) tok/s** (`28.4 ms/tok`) |
| **2-Stream Parallel (`2×200t`, sum / agg)** | **94.19 / 65.04 tok/s** | **96.93 / 71.89** (`140W`: **`99.57 / 72.28`**) | `AR_N2`: **`52.00 / 48.02`** (`AR_N3`: `65.05` / `140W`: **`65.44 tok/s`**) |
| **4-Stream Parallel (`4×200t`, sum / agg)** | **115.82 / 86.54 tok/s** | **120.27 / 92.61** (`140W`: **`121.22 / 93.76`**) | `AR_N4`: **`75.28 / 68.12`** (`140W`: **`75.85 / 68.60`**) · Sampled (`T=0.6, k=56`): **`89.55 agg`** |
| **Prompt Prefill (`2K` / `30K` / `97K` / `150K`)** | **1,747 / 1,761 / — / —** | **1,812 / 1,787 / 1,749 / 1,696** (`140W`: **1,901 / 1,866 / 1,836 / 1,791 tok/s**) | `140W` GTR9 boost: **`+4.4% ~ +5.6%`** (`150K` **`-4.70 s`**), `0` host fallback (`PREFILL_SPLIT=256`) |
| **Per-node GPU Weight & RAM Footprint** | **`108.28 GiB` (`node1`) / `109.51 GiB` (`node0` w/ ViT)** | *(+`~0.6 GiB` RDMA slab)* | **`-200 MiB/node`** GTT arena saved; **`5.7–8.3 GiB`** non-CMA RAM free depending on profile |

---

## 3. Standardized Context Scaling (`0K`–`128K`, Real-Code Corpus, Pure AR vs. DSpark MTP)

Measured with `temperature=0`, non-repeating real Zig/HIP source files, unique nonce per prompt (`cached_tokens = 0`), `B=1`, pure Autoregressive (`draft=false`) and native lossless **DSpark MTP** (`draft=true`) on **Phase 9D (`752925e20`, `kit 615eadfdd3ce`, 80G RDMA + `amd_iommu=off`, 120W Balanced)**:

| Context Depth (`N`) | Cold Prefill `pp` (`tok/s`) | Cold `TTFT` | Pure AR `tg128` (`draft=off`) | `TPOT` (AR) | Native DSpark MTP `tg128` (`draft=on`) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`0K`** *(29t)* | — | **`0.144 s`** | **`34.84 – 35.15 tok/s`** | **`28.4 – 28.7 ms`** | **`59.36 – 85.96 tok/s`** | `59.4` (`57%` acc, `tg128`) · `86.0` (`87%` acc, `code_400`, `AR==MTP` 0-bit) |
| **`512`** *(483t)* | **`821.4 tok/s`** | **`0.59 s`** | **`34.58 tok/s`** | **`28.9 ms`** | — | Cold Engram lookup startup (`+20.2%` vs Phase 8) |
| **`2K`** *(2,035t)* | **`1,561.7 tok/s`** | **`1.30 s`** | **`33.80 tok/s`** | **`29.6 ms`** | — | Real code (`1,812 tok/s` @ 120W / `1,901 tok/s` @ 140W on `prefill_2k`) |
| **`8K`** *(8,175t)* | **`1,718.2 tok/s`** | **`4.76 s`** | **`34.24 tok/s`** | **`29.2 ms`** | **`59.77 tok/s`** (`67.2%` acc) | Warm-prefix follow-up TTFT: **`1.34 s`** (`6.1k tok/s` eff.) |
| **`16K`** *(16,362t)* | **`1,779.2 tok/s`** | **`9.20 s`** | **`34.19 tok/s`** | **`29.3 ms`** | **`57.21 tok/s`** (`66.7%` acc) | Warm-prefix follow-up TTFT: **`1.31 s`** (`12.6k tok/s` eff.) |
| **`32K`** *(32,752t)* | **`1,775.7 tok/s`** | **`18.46 s`** | **`33.96 tok/s`** | **`29.5 ms`** | **`56.37 tok/s`** (`66.9%` acc) | Warm-prefix follow-up TTFT `1.37 s` |
| **`64K`** *(65,499t)* | **`1,763.7 tok/s`** | **`37.17 s`** | **`33.49 tok/s`** | **`29.9 ms`** | **`52.95 tok/s`** (`60.3%` acc) | Warm-prefix follow-up TTFT **`1.41 s`** (`47.7k tok/s` eff.) |
| **`128K`** *(131,060t)* | **`1,714.7 tok/s`** | **`76.49 s`** | **`33.53 tok/s`** | **`29.8 ms`** | **`58.00 tok/s`** (`67.4%` acc) | Sub-30 ms AR decode; warm TTFT **`1.51 s`** (`90.1k tok/s` eff.) |

---

## 4. Interconnect Options & Physical Topology

All three configurations run from the single `main` branch (zero code fork, identical binary/kernels, auto-detected by [`llm.sh`](../tools/dsv41-hip/llm.sh)):

| Option | Physical Cabling | Kernel / Driver Setup | Link Performance | Best For |
| --- | --- | --- | --- | --- |
| **Option 1: Dual USB4 TCP (Default, Cleanest)** | **2 × USB4 40 Gbps cables only** | Stock Ubuntu `thunderbolt_net` + SMU H2H (`0` extra DKMS modules) | Dual-cable `tcp_proxy` + `tcp_host` (`115.8 tok/s` `par4`, `83.4 tok/s` `code`) | Minimal wiring, zero custom RDMA kernel maintenance |
| **Option 2: USB4-over-RDMA (Default IOMMU)** | **2 × USB4 40 Gbps cables + 1 × direct Ethernet cable** (10GbE `enp198s0`, `0.15 ms` RTT) | [`tools/usb4-rdma/`](../tools/usb4-rdma/README.md) (`donnerkeule` + Linux 7.0 `0001`/`0003`/`0005` backports) | **`74.5 Gbps` unidir / `103.6 Gbps` bidir**, `8.8 / 33.1 / 63.3 µs` (`118.9` `par4`, `84.7` `code`) | Lower TTFT & faster multi-stream/prefill with default IOMMU |
| **Option 2+: USB4-over-RDMA + `amd_iommu=off` (Max Perf)** | Same as Option 2 | Same + `sudo ./tools/usb4-rdma/usb4_rdma_ctl.sh iommu-off` (1-file reversible GRUB drop-in) | **`74.2 Gbps` unidir / `115.3 Gbps` bidir**, `8.3 / 32.5 / 63.0 µs` (`86.0` `code`, `120.3 / 92.6` `par4`, `1,963` `70K` / `1,829` `280K` / `1,694` `510K` @ 120W) | Peak verified throughput (`0` lost frames, clean reboot persistence) |

> **Verified Physical Topology (`2 × Beelink GTR9 Pro`)**:
> - Rear USB4 port mapping on both units: **Left port = `0-2` (`domain 0`, `usb4_rdma0/1`)**, **Right port = `1-2` (`domain 1`, `usb4_rdma5/6`)**.
> - Tested 80 Gbps (`40G + 40G`) wiring: **Cable A (`node0 Left` ↔ `node1 Right`)**, **Cable B (`node0 Right` ↔ `node1 Left`)** *(plus optional direct 10GbE Ethernet on `enp198s0` for Option 2)*.
> - Both crossed (`L↔R / R↔L`) and straight (`L↔L / R↔R`) wiring work identically at full 80 Gbps; for `TRANSPORT=rdma`, pair `RDMA_DEV0` and `RDMA_DEV1` on the same physical cable (check `/sys/class/infiniband/usb4_rdma*/node_desc`) and `donnerkeule` stripes automatically across all 4 rails.

For deep kernel-level profiling and ablation history, see [`docs/POST-9D-OPTIMIZATION-ISSUES.md`](POST-9D-OPTIMIZATION-ISSUES.md) and [`docs/FITQ-OPTIMIZATION-REPORT.md`](FITQ-OPTIMIZATION-REPORT.md).
