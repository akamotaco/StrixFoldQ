# Benchmarks & Interconnect Scaling (2 × AMD Strix Halo)

Verified measurements on **2 × Beelink GTR9 Pro** (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X each, SMU H2H, ROCm 10.1 / HIP 7.16, Linux 7.0 with `kho=off`, Zig 0.17.0).

---

## 00. Pure FITQ 2.0 (`3.25 bpw`) Production Suite (`main` / `fitq-2.0`, `5da38aa18`)

Measured on **`2 × Beelink GTR9 Pro`** (**120W quiet mode**, 80G USB4-over-RDMA, `524K ctx / 1M pool / 4 streams`, `GRAPHS=1`, `L2_PREFETCH=1`, `PREFILL_CHUNK=8192`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, `DECODE_DIRECT=1`, `DECODE_FP16_GATHER=draft`, `ATTN_SPLITS_PAR4=draft`, `PROMPT_CACHE_GIB=1.0`, `PROMPT_DISK_GIB=64`, `ENGRAM_PIN_SCALES=1` + `512/768 MiB` row cache, W8A8 Vision `text_image` ON, Unbound v2 sidecar ON, **100% Native HIP `233` kernels / `0` active Triton / `0` active FP8 / `0` VGPR or scratch spills / `0` `isa-lint`**):

### Standard Cold Prefill & Context-Depth Sweep (`2K → 443K`, `cached_tokens = 0`, 120W)

Real repository source code context + Python LRU coding task (`tg200`, `temperature=0`, SSE streaming; `13/13` bit-exact `AR == MTP` SHA-256 parity across all depths and domains, `0` eager graph fallbacks):

| Depth | Prompt tok | Cold TTFT | Cold Prefill (E2E) | Warm KV-Hit TTFT | Decode AR (`draft=off`) | Decode MTP (`draft=on`) | MTP Acc. (`tok/rnd`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2K** | `2,097` | `1.36 s` | **`1,545.0 tok/s`** | `1.28 s` *(0 hit)* | `32.42 tok/s` | **`88.35 tok/s`** | `93.0%` (`5.13`) |
| **4K** | `4,306` | `2.28 s` | **`1,888.3 tok/s`** | **`0.42 s`** *(4,096 hit)* | `32.40 tok/s` | **`74.80 tok/s`** | `75.9%` (`4.44`) |
| **8K** | `9,123` | `4.22 s` | **`2,164.1 tok/s`** | `0.83 s` *(8,192 hit)* | `32.21 tok/s` | **`74.32 tok/s`** | `76.8%` (`4.26`) |
| **16K** | `18,568` | `8.16 s` | **`2,275.4 tok/s`** | **`0.40 s`** *(18,432 hit)* | `32.31 tok/s` | **`84.13 tok/s`** | `87.8%` (`5.00`) |
| **32K** | `37,133` | `15.85 s` | **`2,342.6 tok/s`** | **`0.50 s`** *(36,864 hit)* | `32.08 tok/s` | **`75.08 tok/s`** | `80.4%` (`4.26`) |
| **64K** | `72,502` | `30.91 s` | **`2,345.2 tok/s`** | `0.82 s` *(71,680 hit)* | `32.11 tok/s` | **`72.20 tok/s`** | `81.1%` (`4.08`) |
| **128K** | `149,190` | `63.40 s` | **`2,353.3 tok/s`** | `1.18 s` *(147,456 hit)* | `31.94 tok/s` | **`74.27 tok/s`** | `80.5%` (`4.35`) |
| **443K** | `453,899` | `200.95 s` | **`2,258.7 tok/s`** | **`1.10 s`** *(452,608 hit)* | `31.41 tok/s` | **`64.00 tok/s`** | `70.0%` (`3.85`) |

- **Post-443K Health**: `NonCmaAvail` `6.05 / 6.19 GiB` (post-init) → `5.48 / 5.54 GiB` (after `746,818` cold tokens), **`VmSwap = 0 kB`** on both `node0` and `node1`, **`428,786` RDMA collectives with `host = 0`**, **`0` warnings / `0` clamping / `0` eager fallbacks** on both ranks.

### Domain-Specific 1-Stream Decode (AR vs. MTP, `0K`, 120W)

| Workload | Sampling | Output tok | AR (`draft=off`) | MTP (`draft=on`) | Speedup | MTP Acc. (`tok/rnd`) | AR==MTP SHA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Code** *(Python LRU Cache)* | `T=0` | `320` | `32.42 tok/s` | **`69.51 tok/s`** | **`2.14×`** | `72.7%` (`3.76`) | 0-bit exact (`04c3022f0a9d`) |
| **Korean Reasoning** *(Thinking ON)* | `T=0`, `effort=high` | `600` | `32.46 tok/s` | **`61.99 tok/s`** | **`1.91×`** | `65.8%` (`3.14`) | 0-bit exact (`ace8fa13041f`) |
| **Korean Prose (한국어 산문)** | `T=0` | `320` | `32.40 tok/s` | **`42.68 tok/s`** | **`1.32×`** | `63.0%` (`1.66`) | 0-bit exact (`59da2d5c0957`) |
| **Korean Prose (한국어 산문)** | `T=0.6`, `p=0.95` | `320` | `32.39 tok/s` | **`41.00 tok/s`** | **`1.27×`** | `56.1%` (`1.61`) | 0-bit exact (`2ecea3f4835d`) |
| **English Prose** *(Tech Essay)* | `T=0` | `320` | `32.24 tok/s` | **`47.97 tok/s`** | **`1.49×`** | `59.3%` (`2.27`) | 0-bit exact (`c730d9746195`) |

### Concurrency Scaling (`c=1, 2, 4`, MTP ON, `256 tok/stream`, `T=0`, 120W)

| Concurrency | Per-Stream Avg (Range) | Aggregate Decode (Wall) | Sum of Streams | Burst (`tot/wall`) | Total tok / Wall | MTP Acc. (`tok/rnd`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`c=1` (Code)** | **`79.21 tok/s`** | **`79.14 tok/s`** | `79.21 tok/s` | `75.21 tok/s` | `256 / 3.40 s` | `80.3%` (`4.34`) |
| **`c=2` (Code)** | **`51.25 tok/s`** (`50.5–52.0`) | **`96.72 tok/s`** | `102.50 tok/s` | `93.35 tok/s` | `512 / 5.48 s` | `83.0%` (`3.85`) |
| **`c=4` (Code)** | **`33.16 tok/s`** (`31.6–35.2`) | **`116.82 tok/s`** | `132.63 tok/s` | `114.53 tok/s` | `1,024 / 8.94 s` | `84.7%` (`3.51`) |
| **`c=4` (Mixed Code/EN/KO)** | **`30.18 tok/s`** (`21.9–43.7`) | **`82.50 tok/s`** | `120.71 tok/s` | `81.73 tok/s` | `1,024 / 12.53 s` | `80.4%` (`2.26`) |

### Prefill Phase 2 Controlled A/B (`07f2e1e7d` → `5da38aa18`, 9/9 FP32 `prompt_logits` 0-bit Exact)

Controlled 2-node TP=2 `tf-dsv41-lanes` A/B (`PREFILL_CHUNK=8192`, `MOE_PREFILL_BF16=1`, `--logits-sha 1 --profile 1`, 2 consecutive confirmation passes) verifying Hybrid `BM=64/128` + NT MoE prefill (`gateup_pre128` / `down_pre128[_bf16]`, `pre_route` `max_group=192`, NT weight loads & `down_out` stores for `rows > 256`, `TF_DS_MOE_PREFILL_BM128_MIN=1536`) and single-launch fused `wq_a+wkv` `pair2` (`pre128_plain8_pair2_bf16` / `pre_plain8_pair2_bf16`):

| Prompt (`9/9` FP32 Logits SHA-256 Exact) | Tokens | Baseline (`07f2e1e7d`) | **Phase 2 (`5da38aa18`, Run 1 / Run 2)** | Gain (Run 2) |
| --- | ---: | ---: | ---: | ---: |
| `warmup` | `64` | `0.27 s` | `0.26 s` / **`0.26 s`** | **`-3.7%`** |
| `p20` | `20` | `0.14 s` | `0.14 s` / **`0.14 s`** | `0.0%` |
| `p48` | `48` | `0.22 s` | `0.21 s` / **`0.21 s`** | **`-4.5%`** |
| `p128` | `128` | `0.33 s` | `0.32 s` / **`0.32 s`** | **`-3.0%`** |
| `p512` | `512` | `0.56 s` | `0.55 s` / **`0.55 s`** | **`-1.8%`** |
| `p2048` | `2,048` | `1.26 s` | `1.28 s` / **`1.25 s`** | **`-0.8%`** |
| `p4096` | `4,096` | `2.13 s` | `2.08 s` / **`2.08 s`** | **`-2.3%`** (`-50 ms`) |
| `p8192` | `8,192` | `3.88 s` | **`3.74 s`** / `3.78 s` | **`-2.6%` to `-3.6%`** |
| `p16384` | `16,384` | `7.27 s` | `7.01 s` / **`6.98 s`** | **`-4.0%`** (`-290 ms`, `2,254 → 2,347 tok/s`) |
| **Suite Avg `prefill_ms`** (`9` prompts) | — | `1,779.1 ms` | `1,729.2 ms` / **`1,726.2 ms`** | **`-3.0%`** (`0` decode regression: `41.10 → 41.26 ms`) |

- **Single-GPU 3.25 bpw MoE Microbench (`E=384, D=5120, I=1152`)**: `M=1024`: `15.36 → 15.10 ms` (`-1.7%`, BM64+NT) · `M=2048`: `19.46 → 18.95 ms` (`-2.6%`) · `M=4096`: `30.92 → 29.01 ms` (**`-6.2%`**, `-1.91 ms/layer`).

### Waves 4–6B Controlled A/B Progression (`0-bit Exact Target`, `200 tok/stream`, 120W)

Identical prompt suite (`bench_ab.py`, **10/10 decode `sha_match=True` vs `40936331717e`**, `AR == MTP = True`) comparing Wave 3 baseline (`409363317`), Wave 5 (`162c33096`, Wave 4A–4D.1 + MoE MLP2/NT + LM-head NT loads), and Wave 6B (`4c8985dc0`, `-120+` decode launches/round via single-launch `small2_unrot2`/`small2_swiglu_fq4`/`route_dec_fused`, 5-WG/WGP XOR-swizzled `aux.index_dec`, VRAM recovery & dead-code cleanup):

| Benchmark (`10/10 0-bit SHA Match`) | Wave 3 (`409363317`) | Wave 5 (`162c33096`) | **Wave 6B (`4c8985dc0`)** | vs Wave 3 |
| --- | ---: | ---: | ---: | ---: |
| **1S MTP Code** (`T=0` / `T=0.6`) | `57.57` / `55.21 tok/s` | `58.86` / `56.68 tok/s` | **`59.82` / `57.62 tok/s`** | **`+3.91%` / `+4.37%`** |
| **1S AR Code** (`T=0`) | `31.54 tok/s` | `31.71 tok/s` | **`32.20 tok/s`** | **`+2.09%`** |
| **1S MTP Korean** (`T=0` / `T=0.6`) | `45.17` / `46.29 tok/s` | `45.97` / `47.34 tok/s` | **`47.19` / `48.44 tok/s`** | **`+4.47%` / `+4.64%`** |
| **1S AR Korean** (`T=0`) | `31.34 tok/s` | `31.45 tok/s` | **`32.21 tok/s`** | **`+2.78%`** |
| **1S MTP / AR English** (`T=0`) | `47.17` / `31.37 tok/s` | `48.79` / `31.45 tok/s` | **`49.76` / `31.98 tok/s`** | **`+5.49%` / `+1.94%`** |
| **Par4 MTP Code** (`T=0`, agg / sum) | `93.39` tok/s | `98.80` / `111.32 tok/s` | **`98.74` / `111.47 tok/s`** | **`+5.73%`** |
| **Par4 MTP Mixed** (`T=0`, agg / sum) | `83.99` tok/s | `86.38` / `104.30 tok/s` | **`86.55` / `104.51 tok/s`** | **`+3.05%`** |

### Phase 1–3 & Wave 1–3 Controlled A/B Progression (`0-bit Exact Target`, `200 tok/stream`, 120W)

Identical prompt suite (`bench_decode_p0` & `bench_prefill_w3`) comparing pre-Phase-1 baseline (`cd1d20ba1`), Phase 1–3 (`c5d014398`, `Drafter.absorb` fix + calibrated `ROUND_MS`/`DRAFT_MS` + Phase 1–3 kernels + `DECODE_FP16_GATHER=draft` / `ATTN_SPLITS_PAR4=draft`), and Wave 1–3 (`409363317`, dedup + `tf_ds_nt_store` + ABI v2 64B RDMA + fast `launchBuffer` + WHT128 `NoHoist` + `SpecM34` + `fillSplit`/Engram overlap + `gateup_pre` double-buffer + `topk_i64` 100% occ):

| Benchmark (`0-bit SHA Match`) | Pre-Phase-1 (`cd1d20ba1`) | Phase 1–3 (`c5d014398`) | Wave 1–3 (`409363317`) | Total Gain |
| --- | ---: | ---: | ---: | ---: |
| **1S MTP Code** (`T=0` / `T=0.6`) | `56.80` / `42.02 tok/s` | `65.24` / `71.98 tok/s` | **`65.45` / `72.11 tok/s`** | **`+15.2%` / `+71.6%`** |
| **1S MTP Korean / English** (`T=0`) | `28.13` / `32.80 tok/s` | `42.16` / `40.38 tok/s` | **`42.10` / `40.77 tok/s`** | **`+49.7%` / `+24.3%`** |
| **Par2 / Par4 MTP Code** (`T=0`) | `56.55` / `75.71 tok/s` | `78.06` / `103.28 tok/s` | **`77.86` / `104.32 tok/s`** | **`+37.7%` / `+37.8%`** |
| **Par4 MTP Mixed** (`T=0` / `T=0.6`) | `61.27` / `61.81 tok/s` | `77.31` / `77.92 tok/s` | **`76.45` / `78.11 tok/s`** | **`+24.8%` / `+26.4%`** |
| **Cold Prefill `2K` (`2,864t`)** | — | `1,696.4 tok/s` (`1,689 ms`) | **`1,756.4 tok/s` (`1,631 ms`)** | **`+3.54%` (`-58.7 ms`)** |
| **Cold Prefill `4K` (`5,771t`)** | — | `2,066.9 tok/s` (`2,792 ms`) | **`2,091.1 tok/s` (`2,760 ms`)** | **`+1.17%` (`-32.4 ms`)** |
| **Cold Prefill `8K` (`11,699t`)** | — | `2,214.6 tok/s` (`5,283 ms`) | **`2,236.1 tok/s` (`5,232 ms`)** | **`+0.97%` (`-50.7 ms`)** |

### Memory Footprint & Internal FITQ 2.0 Track 4-A → 4-B+ Optimization Progression

- **Weights Loaded / Node**: **`108.09 GiB`** (`int8row` embed + Pure FITQ 2.0 `3.25 bpw` main + `fq2`/`fq4` MTP); Unbound v2 sidecar (`5.03 GiB`/node) patches `568/568` entries in-place (`0 MiB` extra VRAM).

| Stage | Commit | Active Triton | Active FP8 | 9K Cold Prefill | 1S Decode (P1 / P2) | Par4 (`384 tok`) | Weights / Node |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `opt3d` | `be5125a0a` | >0 | 7 kernels | `2,303.8 tok/s` | `70.8 tok/s` | `82.1 tok/s` | `108.25 GiB` |
| `opt4a3` *(Track 4-A)* | `9228874e0` | **0** | 7 kernels | `2,332.5 tok/s` | `74.2 / 75.5 tok/s` | `82.4 tok/s` (`4.663 s`) | `108.25 GiB` |
| `opt4b` *(Track 4-B)* | `05afe375a` | **0** | **0** | `2,332.8 tok/s` | `71.7 / 73.5 tok/s` | `80.5 tok/s` (`4.771 s`) | `108.09 GiB` |
| **`opt4b2` *(Track 4-B+)*** | `146ecefd7` | **0** | **0** | **`2,318.7 tok/s`** | **`71.8 / 72.8 tok/s`** | **`83.3 tok/s` (`4.608 s`)** | **`108.09 GiB`** |
| **Cleanup (`fp8.hip` removed)** | `cd1d20ba1` | **0** | **0** | Verified (Unbound 2-node) | Verified | Verified (`0` warnings) | **`108.09 GiB`** |

---

## 0. Archived: 120W Balanced Suite — Legacy FITQ 1.5 Pro (`31f5ba8916bd`, `fitq-1.5` branch)

Measured on **`deploy 31f5ba8916bd` / `kit a9b8c9517604`** (80G USB4-over-RDMA + `amd_iommu=off`, `wide --fitq15-unbound` `524K ctx / 2M pool / 4 streams`, **120W Balanced quiet mode**, `PREFILL_CHUNK=8192` `2×4096` split-zip, `COLL_SLOT_KIB=4352` + `COLL_DIRECT_KIB=163840`, `DECODE_DIRECT=1`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, **`ENGRAM_MLOCK=1`** [`1,533.7 / 1,789.7 MiB` locked on `node0`/`node1`], **`ENGRAM_L1_CACHE_PCT=80`** [`R0=512 MiB (L0=409.6/L1=102.4)`, `R1=768 MiB (L0=614.4/L1=153.6)`], early decode `engramAhead` before `setGlue`+`Stretch 0`, `temperature=0`, `THINKING=0`):

- **Eliminated `node1` Swap Thrashing & Restored Perfect 2-Node GPU Symmetry**: Previously, unfaulted `LayerCache.w_buf` + `ENGRAM_ROW_CACHE_MIB_R1=1536` (clamped to `1133 MiB`) allowed `kswapd` (`vm.swappiness=60`) to swap out `875 MiB` of `tf-dsv41-lanes` (`405 MiB` of `ScalePin + LayerCache`, `95 MiB` of `EngramHost`, `243 MiB` heap), causing up to `55,405` synchronous `QD=1` major page faults per 11K prefill (`51.6%` `node1` GPU utilization, `2.1–3.0 s` `coll.collect` waits on `node0`). Locking hot Engram/AIO buffers with `mlock()` and sizing `R1=768 MiB` (`80%` on L1 = `614.4 MiB` > prior `566 MiB`, `-365 MiB` total RAM) drove **`VmSwap = 0 kB`** and **`pswpout = 0`** across the entire **1.14M-token** sweep (`MemAvailable 4.25 / 4.07 GiB` post-432K), equalized dashboard GPU utilization to **`node0 99.6% (119.2W)` vs `node1 99.7% (118.7W)` (`-0.13%p` gap across 171 active samples)**, and achieved **`0/0` RDMA `rx_lost_frames`** and **`0/0` collectives warnings**.

### Cold Prefill Scaling (`2K` → `429K`, `cached=0`, 120W Balanced)

| Benchmark | Prompt Tokens | Prior `4K` 120W (`d6d8e8c56` / `48498e7c`) | Prior `8K` 120W (`367d5097f`, 1.0) | **Latest `8K` + `mlock` 120W (`31f5ba891`, 1.5 Pro)** | **Latest TTFT (120W)** | vs Prior `4K` 120W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`code_2k`** *(Zig/HIP)* | `2,481` | — | `1,491.6 tok/s` (`1.66 s`) | **`1,580.5 tok/s`** | **`1.57 s`** | **`+6.0%`** *(vs `367d`)* |
| **`code_8k`** *(Zig/HIP)* | `7,537` | `1,867.8 tok/s` (`4.54 s`) | `2,103.3 tok/s` (`3.58 s`) | **`2,111.5 tok/s`** | **`3.57 s`** | **`+13.0%`** |
| **`code_16k`** *(Zig/HIP)* | `18,429` | `2,081.7 tok/s` (`7.92 s`) | `2,199.4 tok/s` (`8.38 s`) | **`2,301.9 tok/s`** | **`8.01 s`** | **`+10.6%`** (`+4.7%` vs `367d`) |
| **`code_32k`** *(Zig/HIP)* | `32,536` | `2,099.3 tok/s` (`15.45 s`) | `2,321.3 tok/s` (`14.02 s`) | **`2,315.6 tok/s`** | **`14.05 s`** | **`+10.3%`** (`-1.40 s`) |
| **`code_64k`** *(Zig/HIP)* | `68,156` | `2,092.9 tok/s` (`32.38 s`) | `2,293.7 tok/s` (`29.71 s`) | **`2,314.7 tok/s`** | **`29.44 s`** | **`+10.6%`** (`-2.94 s`) |
| **`code_128k`** *(Zig/HIP)* | `141,682` | `2,046.7 tok/s` (`68.41 s`) | `2,299.7 tok/s` (`61.61 s`) | **`2,317.5 tok/s`** | **`61.14 s`** | **`+13.2%`** (`-7.27 s`) |
| **`synth_64k`** *(Log)* | `59,151` | `2,204.9 tok/s` (`26.77 s`) | `2,351.8 tok/s` (`25.15 s`) | **`2,373.0 tok/s`** | **`24.93 s`** | **`+7.6%`** (`-1.84 s`) |
| **`code_290k`** *(Zig/HIP)* | `296,723` | `1,966.7 tok/s` (`147.59 s`) | `2,264.4 tok/s` (`131.04 s`) | **`2,277.2 tok/s`** | **`130.30 s`** | **`+15.8%`** (`-17.3 s`) |
| **`code_432k`** *(Zig/HIP)* | `429,072` | `1,859.9 tok/s` (`232.45 s`) | `2,212.2 tok/s` (`193.96 s`) | **`2,230.7 tok/s`** | **`192.35 s`** | **`+19.9%`** (`-40.1 s`) |

### Decode, Parallel, Context Depth & Vision E2E (`31f5ba8916bd`, 120W Balanced)

| Workload | Throughput / Latency | Verification & Notes |
| --- | ---: | --- |
| **0K Code (`400t` LRU / `128t` RB-Tree, MTP)** | **`73.00` / `70.95 tok/s`** | `AR==MTP` 0-bit SHA (`37.10–37.24 tok/s` AR, `26.9–27.0 ms`) |
| **0K Prose (`300t` Raft) / Korean (`200t`, MTP)** | **`56.84` / `46.79 tok/s`** | `AR==MTP` 0-bit SHA (`37.54–37.66 tok/s` AR, `26.6 ms`) |
| **Parallel Decode (`2×200t` / `4×200t`, MTP)** | **`91.86` / `112.51 agg tok/s`** | Sum `100.33` / `125.29 tok/s`, **`2/2` & `4/4` `B4==B1`** 0-bit match |
| **Context Depth AR (`2K` / `8K` / `32K` / `64K` / `142K`)** | **`36.83` / `37.10` / `38.37` / `38.23` / `36.05 tok/s`** | Warm KV-hit TTFT `0.62–1.29 s` (`0.62 s` at `142K`), `26.1–27.8 ms/tok` |
| **Context Depth MTP (`2K` → `142K`, `tg128`)** | **`86.70` – `98.52 tok/s`** | **`6/6` `AR==MTP`** 0-bit match (`98.52` @ `8K`, `98.37` @ `32K`, `97.95` @ `142K`) |
| **Vision E2E (`1680×1050` PNG, W8A8 WMMA)** | **`1.52 s` cold / `1.04 s` hit / `3.57 s` (`3×`)** | `1.19 s/img` on `3×` burst, `636 MiB` W8A8 ViT |
| **Short-Request Cut-In (`81.7K` cold prefill)** | **`4.62 s` TTFT** (`35.79 s` bg total) | `8K` chunk boundary (`--prefill-chunk=4096` restores `~2.1 s` cut-in) |

---

## 0b. Prior 120W Balanced Suite — Pack A–D (`8K` Split-Zip + Kernel Fusions + W8A8 Vision, `367d5097f261`, FITQ 1.0 Unbound)

Measured on **`deploy 367d5097f261` / `kit a9b8c9517604`** (80G USB4-over-RDMA + `amd_iommu=off`, `wide --unbound` `524K ctx / 2M pool / 4 streams`, **120W Balanced quiet mode**, `PREFILL_CHUNK=8192` `2×4096` split-zip, compact RDMA slab `COLL_SLOT_KIB=4352` + `COLL_DIRECT_KIB=163840` (`4×160 MiB + 496 MiB` Engram direct), `DECODE_DIRECT=1`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, `temperature=0`, `THINKING=0`, **`211/211` native HIP kernels `0` scratch spills**, `isa-lint: 212 functions / 0 fp16 mix`, `ENGRAM_PIN_SCALES=732.4 MiB` active on both ranks, **`104,073` RDMA collectives with `host = 0` and `0` warnings**, `rx_lost_frames` `node0 Δ=0` / `node1 Δ=+1`):

### Cold Prefill Scaling (`8K` → `429K`, `cached=0`, 120W Balanced)

| Benchmark | Prompt Tokens | Prior `4K` 120W (`d6d8e8c56` / `48498e7c`) | Prior `4K` 140W (`d6d8e8c56`) | **Latest `8K` + Pack A–D 120W (`367d5097f`)** | **Latest TTFT (120W)** | vs Prior 120W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`code_8k`** *(Zig/HIP)* | `7,532` | `1,867.8 tok/s` (`4.54 s`) | `2,086.2 tok/s` | **`2,103.3 tok/s`** | **`3.58 s`** | **`+12.6%`** |
| **`code_16k`** *(Zig/HIP)* | `18,430` | `2,081.7 tok/s` (`7.92 s`) | `2,181.8 tok/s` | **`2,199.4 tok/s`** | **`8.38 s`** | **`+5.7%`** *(22.8K: `2,305.5`)* |
| **`code_32k`** *(Zig/HIP)* | `32,533` | `2,099.3 tok/s` (`15.45 s`) | `2,211.4 tok/s` | **`2,321.3 tok/s`** | **`14.02 s`** | **`+10.6%`** (`-1.43 s`) |
| **`code_64k`** *(Zig/HIP)* | `68,153` | `2,092.9 tok/s` (`32.38 s`) | `2,210.4 tok/s` | **`2,293.7 tok/s`** | **`29.71 s`** | **`+9.6%`** (`-2.67 s`) |
| **`code_128k`** *(Zig/HIP)* | `141,683` | `2,046.7 tok/s` (`68.41 s`) | `2,164.7 tok/s` | **`2,299.7 tok/s`** | **`61.61 s`** | **`+12.4%`** (`-6.80 s`) |
| **`synth_64k`** *(Log)* | `59,154` | `2,204.9 tok/s` (`26.77 s`) | `2,328.8 tok/s` | **`2,351.8 tok/s`** | **`25.15 s`** | **`+6.7%`** (`-1.62 s`) |
| **`code_290k`** *(Zig/HIP)* | `296,727` | `1,966.7 tok/s` (`147.59 s`) | — | **`2,264.4 tok/s`** | **`131.04 s`** | **`+15.1%`** (`-16.5 s`) |
| **`code_432k`** *(Zig/HIP)* | `429,074` | `1,859.9 tok/s` (`232.45 s`) | — | **`2,212.2 tok/s`** | **`193.96 s`** | **`+18.9%`** (`-38.5 s`) |

### Decode, Parallel, Context Depth & Vision E2E (`367d5097f261`, 120W Balanced)

| Workload | Throughput / Latency | Verification & Notes |
| --- | ---: | --- |
| **0K Code (`400t` LRU / `128t` RB-Tree, MTP)** | **`86.84` / `66.61 tok/s`** | `AR==MTP` 0-bit SHA match (`35.2–35.4 tok/s` AR via LAN proxy) |
| **0K Prose (`300t` Raft) / Korean (`200t`, MTP)** | **`54.10` / `45.68 tok/s`** | `AR==MTP` 0-bit SHA match |
| **Parallel Decode (`2×200t` / `4×200t`, MTP)** | **`95.51` / `119.02 agg tok/s`** | Sum `104.90` / `132.58 tok/s`, **`2/2` & `4/4` `B4==B1`** 0-bit match |
| **Context Depth AR (`2K` / `16K` / `64K` / `142K`)** | **`34.65` / `36.05` / `35.98` / `34.34 tok/s`** | Warm KV-hit TTFT `0.55–1.35 s` (`0.57 s` at `142K`) |
| **Context Depth MTP (`2K` → `142K`, `tg128`)** | **`83.71` – `96.79 tok/s`** | **`6/6` `AR==MTP`** 0-bit match (`85.82 tok/s` at `142K`) |
| **Vision E2E (`1680×1050` PNG, W8A8 WMMA)** | **`1.45 s` cold / `0.77 s` hit / `3.51 s` (`3×`)** | ViT tower `636 ms` (`3×` `1,790 ms` = `596.7 ms/img`), **`636 MiB`** on GPU |
| **Short-Request Cut-In (`81.7K` cold prefill)** | **`4.57 s` TTFT** (`36.1 s` bg total) | `8K` chunk boundary (`--prefill-chunk=4096` restores `~2.1 s` cut-in) |

### Pack A–D Offline TP=2 Progression (`tf-dsv41-lanes`, FITQ 1.5 Pro Apex vs. FITQ 1.0)

| Stage | Configuration | `code_8k` (`8,192t`) | `code_16k` (`16,384t`) | `code_64k` (`65,536t`) | Verification |
| --- | :--- | ---: | ---: | ---: | :--- |
| **Baseline** | FITQ 1.5 Pro (`4K` split-zip) | `4.13 s` (`1,984 tok/s`) | `7.83 s` (`2,092 tok/s`) | — | FITQ 1.0 @ 16K: `7.44 s` |
| **+ Pack A** | Compact RDMA slab (`4352 KiB`) + ZC direct | `3.86 s` (`2,122 tok/s`) | `7.54 s` (`2,173 tok/s`) | `30.17 s` (`2,172 tok/s`) | `0-bit SHA`, `-1 GiB/node` RAM |
| **+ Pack B** | FITQ 1.5 V8 per-row A8 (`Mode 2`, `M>64`) | `3.81 s` (`2,150 tok/s`) | `7.42 s` (`2,208 tok/s`) | `29.68 s` (`2,208 tok/s`) | Gate-1 `HC_flips 0/211`, `PPL -1.23%` |
| **+ Pack C** | `PREFILL_CHUNK=8192` (`2×4096`, `160 MiB` dir) | `3.55 s` (`2,308 tok/s`) | `6.89 s` (`2,378 tok/s`) | `27.53 s` (`2,381 tok/s`) | `HC_flips 0/211`, `PPL -1.24%/-1.41%` |
| **+ Pack D** | Fused `sparse_attn_rot1024` + `hc_mix_pf_c` (1.5) | **`3.50 s` (`2,341 tok/s`)** | **`6.82 s` (`2,402 tok/s`)** | **`27.22 s` (`2,408 tok/s`)** | **10/10 `0-bit SHA` match** vs Pack C |
| **+ Pack D** | Same Pack A/C/D on **FITQ 1.0** (`8K`) | `4.80 s` *(cold)* | **`6.86 s` (`2,388 tok/s`)** | **`27.37 s` (`2,394 tok/s`)** | **0-bit SHA match** vs Pack C |

- **Pack D Kernel Fusions (0-bit exact)**: `aux.sparse_attn_rot1024` fuses 1-pass sparse attention + inv-RoPE + `rot_q_1024` A8 quantization inside the existing `42,752 B` LDS envelope with an explicit gfx11 `s_waitcnt vmcnt(0)` prefetch barrier (`-0.485` to `-0.606 ms/layer` @ 4096 rows); `aux.hc_mix_pf_c` + `aux.hc_finish_c` emit `c_out` post-mix from LDS via 16B `__builtin_nontemporal_store` (`-0.276 ms/sublayer` @ 4096 rows).
- **Rank-0 W8A8 ViT Headroom Fix (`367d5097f`)**: Reduced stale FP16 `vit_margin` (`1536 → 768 MiB`) to match the `636 MiB` W8A8 Vision tower so `ENGRAM_PIN_SCALES=732.4 MiB` stays pinned on Rank 0 under `wide` + `PREFILL_CHUNK=8192` (`NonCmaAvail 6.70 GiB` post-init, `4.84 / 5.41 GiB` free after `1.1M+` tokens stress).

---

## 1. Historical: Cold Prefill 4K Split-Zip + Zero-Copy Direct RDMA A/B Suite (`d6d8e8c56161`)

Measured on **`deploy d6d8e8c56161` / `kit b0747fbf0283`** (80G USB4-over-RDMA + `amd_iommu=off`, `wide --unbound` `524K ctx / 2M pool / 4 streams`, `PREFILL_CHUNK=4096` `2×2048` split-zip, `COLL_SLOT_KIB=51264` + `4×80 MiB` zero-copy direct RDMA gather buffers, `temperature=0`, `THINKING=0`, **`cached_tokens = 0`** on every case, **`112/112` native HIP kernels `0` spills**, **`7/7` 0-bit SHA-256 parity** vs `d11d7e703de7`, **`host = 0`** across `38,688` collectives, **`rx_lost_frames Δ = 0`** across all 8 RDMA rails):

### Real Zig/HIP Code & Synthetic Cold Prefill Progression (`2K` → `4K` Split-Zip → `4K` + ZC-RDMA)

| Benchmark | Prompt Tokens | Baseline `2K` 120W (`f700cec9de0b`) | `4K` Split-Zip 120W (`d11d7e703de7`) | **`4K` + ZC-RDMA 120W (`d6d8e8c56161`)** | **`4K` + ZC-RDMA 140W (`boost-140w`)** | vs Base 120W (`120W` / `140W`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`code_8k`** *(Zig/HIP)* | `8,479` | `5.90 s` (`1,437.3 tok/s`) | `4.69 s` (`1,808.3 tok/s`) | **`4.54 s` (`1,867.8 tok/s`)** | **`4.06 s` (`2,086.2 tok/s`)** | **`+29.9%` / `+45.1%`** |
| **`code_16k`** *(Zig/HIP)* | `16,482` | `9.28 s` (`1,775.8 tok/s`) | `8.45 s` (`1,951.0 tok/s`) | **`7.92 s` (`2,081.7 tok/s`)** | **`7.55 s` (`2,181.8 tok/s`)** | **`+17.2%` / `+22.9%`** |
| **`code_32k`** *(Zig/HIP)* | `32,436` | `18.06 s` (`1,796.5 tok/s`) | `16.44 s` (`1,973.3 tok/s`) | **`15.45 s` (`2,099.3 tok/s`)** | **`14.67 s` (`2,211.4 tok/s`)** | **`+16.9%` / `+23.1%`** |
| **`code_64k`** *(Zig/HIP)* | `67,765` | `38.14 s` (`1,776.7 tok/s`) | `34.50 s` (`1,964.3 tok/s`) | **`32.38 s` (`2,092.9 tok/s`)** | **`30.66 s` (`2,210.4 tok/s`)** | **`+17.8%` / `+24.4%`** |
| **`code_128k`** *(Zig/HIP)* | `140,019` | `80.66 s` (`1,736.5 tok/s`) | `72.84 s` (`1,922.4 tok/s`) | **`68.41 s` (`2,046.7 tok/s`)** | **`64.68 s` (`2,164.7 tok/s`)** | **`+17.9%` / `+24.7%`** (`-12.3 s` / `-16.0 s`) |
| **`synth_64k`** *(Log)* | `59,020` | `30.47 s` (`1,937.0 tok/s`) | `28.73 s` (`2,054.2 tok/s`) | **`26.77 s` (`2,204.9 tok/s`)** | **`25.34 s` (`2,328.8 tok/s`)** | **`+13.8%` / `+20.2%`** |
| **Total 324K Cold** | `324,201` | `182.51 s` (`1,776.6 tok/s`) | `165.64 s` (`1,957.3 tok/s`) | **`155.46 s` (`2,085.4 tok/s`)** | **`146.97 s` (`2,205.9 tok/s`)** | **`+17.4%` (`-27.0 s`) / `+24.2%` (`-35.5 s`)** |
| **`code_160` Decode** | `52` (+160t) | `67.2 tok/s` | `67.0 tok/s` (`0-bit SHA`) | **`66.3` / `69.7` warm** (`0-bit SHA`) | **`71.6 tok/s`** | `0%` reg / **`+6.6%`** |

### Key Cold Prefill Optimizations & Memory/Link Footprint (`d11d7e703de7` → `d6d8e8c56161`)

- **Zero-Copy Direct RDMA Gather (`d6d8e8c56161`)**: Allocates 4 disjoint `80 MiB` (`320 MiB`) `hipHostMalloc(mapped|coherent)` direct buffers (`ga0`/`gm0`/`ga1`/`gm1`) inside the RDMA `mr_rx` slab and chains unsignaled `IBV_WR_RDMA_WRITE` payload + signaled `IBV_WR_RDMA_WRITE_WITH_IMM` 64B trailer directly between peers, skipping GPU `stage`/`collect` copies (eliminating ~6.4 GiB/chunk LPDDR5X bounce traffic, **`+6.4%–+7.3%`** over `d11d7e703de7`, and shrinking GPU Arena **`-160 MiB`** to **`4.50 / 4.55 GiB`**).
- **Fused Prefill `fp8_shared_swiglu_pre_128` + Pipelined `fp8_gemm_wmma_128` (`d6d8e8c56161`)**: Fuses dense shared-expert `gate`+`up`+`SiLU` into one `BM=128, BN=64, BK=64` (`4×2` waves, `32 KiB` LDS, inverse-128×128 K-stagger swizzle, `0` bit diffs, `0` spills) kernel and adds LDS software pipelining to `fp8_gemm_wmma_128` (`186 VGPR`, `0` spills).
- **Fused Prefill `fitq_lin_pre_t4_*_bf16_rope` (`d6d8e8c56161`)**: Fuses forward RoPE into `wq_b` (`pre_t4_bf16_rope`/`128`/`256`, identical VGPRs `91`/`91`/`112`, `0` spills), removing 20 standalone prefill RoPE launches per chunk.
- **`4K` Split-Zip (`2×2048`) + Shared Ephemeral `Chunk` Scratch (`d11d7e703de7`)**: Halves per-token MoE LPDDR5X weight sweeps (`47.5 GiB` across 20 encoder layers; `rocprofv3` `-13.4%` `gateup_pre`, `-14.7%` `down_pre`, `-6%` `hc_mix_pf`/`fitq_lin_pre_t4`/`fp8_gemm`) while preserving `2048`-token `sf-disk`/reuse-mark boundaries.
- **Overlapped `Zip.next` Engram Phase-1, `aux_gate.hip` Swizzle & `fitq_moe.hip` V2 (`d11d7e703de7`)**: Eliminated `+2,378.5 ms` of synchronous Engram Phase-1 stalls (`COLL_SLOT_KIB=51264`), fixed `aux_gate` `R=2048` L2/MALL thrashing (`2.169 → 0.992 ms`, `2.19×`), and added `fitq_moe` V2 WideBK + 2×-pipelined `WmmaChunkT3` (`VGPR 93/95 ≤ 96`, `0` spills).
- **Runtime Headroom (`wide --unbound`, 524K ctx / 2M pool / 4 streams / ViT / DSpark / Engram R0=256M R1=1536M)**: Arena **`4.50 / 4.55 GiB`** (`-160 MiB`), RDMA `8 × 51264 KiB` slots + `4 × 81920 KiB` direct bufs (`1121 MiB` coherent slab, `host = 0`, `rx_lost_frames Δ = 0`), post-init `NonCmaAvail` **`7.55 GiB`** (`node0`) / **`7.51 GiB`** (`node1`) (`5.57 / 5.14 GiB` post-140K).

### Long-Context (`280K` / `420K`) Cold Prefill & FP32-Score Indexer A/B (`kit 48498e7c6f1c`, 120W)

Measured back-to-back on the exact same `524K ctx / 1M pool / 4 streams` 120W Balanced config (`PREFILL_CHUNK=4096` `2×2048` split-zip, `cached_tokens = 0`, `temperature = 0`, **`3/3` 0-bit SHA-256 parity** vs `d6d8e8c56161`, **`114/114` native HIP kernels `0` spills / `0` flat**, **`10,777` RDMA gathers with `host = 0`**):

| Benchmark | Prompt Tokens | Baseline 120W (`d6d8e8c56161`) | **Optimized 120W (`kit 48498e7c6f1c`)** | Gain (`Δ TTFT` / `%`) | 0-bit SHA Match |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`code_280k`** *(Zig/HIP)* | `290,266` | `150.20 s` (`1,932.6 tok/s`) | **`147.59 s` (`1,966.7 tok/s`)** | **`-2.61 s` (`+1.8%`)** | `True` (`50af0df43bc2`) |
| **`code_420k`** *(Zig/HIP)* | `432,328` | `236.35 s` (`1,829.2 tok/s`) | **`232.45 s` (`1,859.9 tok/s`)** | **`-3.90 s` (`+1.7%`)** | `True` (`f39520a0a1c7`) |
| ↳ `420K` tail (`393K..432K`) | `39,112` | `1,525.7 tok/s` | **`1,568.9 tok/s`** | **`+2.8%`** | — |
| **GPU Arena VRAM / node** | — | `3.63 GiB` (`3,978 MB`) | **`3.44 GiB` (`3,777 MB`)** | **`-192.0 MiB / node`** | — |
| **Rank 0 Engram Disk Reads** | `17.49M` lookups | `3,309,127` (`72.9%` hit, `R0=256M`) | **`2,334,507` (`80.9%` hit, `R0=512M`)** | **`-29.5%` disk I/O (`+8.0%p` hit)** | — |

- **FP32-Score + `int64` `tmax` Pruned Indexer Pipeline (`aux.index_rows_st` + `aux.topk_pruned_f32`)**: Replaces 8B `int64` `ch.keys` NT writes with 4B `fp32` scores (halving indexer+topk DRAM traffic, doubling row-block `rb`, and aligning `rb` to `RT=8`), adds `readfirstlane` SGPR base pointers, full-tile fast path, and DPP/swizzle `max16_i64` (`203 VGPR, 41 SGPR, 34,816 B LDS, 6 waves/SIMD, 0 spills`), paired with `aux.topk_pruned_f32` (`global_load_b128` half-wave tile loads, `120 VGPR, 0 spills`) and 60-WG `eff60`-optimal `indexGrid` (`99.5–100%` CU efficiency). Standalone indexer+topk pipeline gain per 4K chunk (3 encoder layers, 120W): **`-8.7%` at 131K (`186.4 → 171.5 ms`), `-9.9%` at 432K (`605.5 → 551.0 ms`), `-13.9%` at 512K (`735.8 → 645.9 ms`)**, reaching **`41.2 TF/s` (`81%` of 120W `gfx1151` BF16 WMMA peak)**.
- **Arena & Engram Rebalancing**: Aliasing `sh.score = sh.keys` (`-64 MiB`) and skipping unused `pbufs.tpos`/`cand` (`-130 MiB`, `+2 MiB` `tmax`) saves **`-192 MiB/node`** of GPU Arena VRAM, offsetting the `DEFAULT_ENGRAM_CACHE_R0` bump (`256 → 512 MiB`, `2.03M` slots) so `node0` post-init `NonCmaAvail` stays flat (`8.74 → 8.65 GiB`) while `node1` gains **`+0.24 GiB`** (`8.64 → 8.88 GiB`).

---

## 2. Unified 120W Balanced Decode, Parallel & Vision Suite (`33beb4fa9993`)

Single-session end-to-end measurement at **120W Balanced (quiet)** on **`deploy 33beb4fa9993` / `kit ba9143ac7af8`** (80G USB4-over-RDMA + `amd_iommu=off`, `wide --unbound` `524K ctx / 2M pool / 4 streams`, `temperature=0`, `THINKING=0`, **`108/108` native HIP kernels `0` scratch spills & `0` hot K-loop SGPR spills**, `dec_t4_bf16_rope` `4 blks/MP` occupancy restored, **100% 0-bit SHA parity**, **`rx_lost_frames Δ = 0`** across all 8 RDMA rails):

### Single-Stream Decode (`0K`, MTP vs. Pure AR)

| Workload | Output Tokens | DSpark MTP (`draft=on`) | Pure AR (`draft=off`) | AR `TPOT` | `AR == MTP` 0-bit SHA |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Code (Python LRU + TTL)** | `400` | **`74.12 tok/s`** | `35.79 tok/s` | `27.9 ms` | `True` (`3e8a59a34534`) |
| **Code (C RB-Tree)** | `128` | **`62.22 tok/s`** | `35.79 tok/s` | `27.9 ms` | `True` (`95ba910f1e48`) |
| **Prose (Raft Consensus)** | `300` | **`54.17 tok/s`** | **`35.80 tok/s`** | `27.9 ms` | `True` (`44fe6fc98707`) |
| **Korean (Four Seasons)** | `200` | **`47.29 tok/s`** | `35.78 tok/s` | `27.9 ms` | `True` (`6056cd23334b`) |

### Multi-Stream Parallel Decode (`DRAFTS=1`, `200t/stream`)

| Concurrency | Total Tokens | Wall Time | Aggregate Throughput | Per-Stream Sum | `B=4 == B=1` 0-bit SHA |
| --- | ---: | ---: | ---: | ---: | :---: |
| **2 Streams (`2 × 200t`)** | `400` | `5.12 s` | **`78.12 tok/s`** | `105.76 tok/s` | — |
| **4 Streams (`4 × 200t`)** | `800` | `9.02 s` | **`88.71 tok/s`** | **`127.49 tok/s`** | **`4/4` (`100%`)** |

### Context Depth Scaling (`2K` → `164K`, Non-Repeating Real Source Corpus)

| Depth | Prompt Tokens (`cached=0`) | Cold Prefill | Cold TTFT | Warm KV-Hit TTFT | Pure AR (`tg128`) | AR `TPOT` | DSpark MTP (`tg128`) | `AR == MTP` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`2K`** | `2,545` | `1,376.0 tok/s` | `1.85 s` | `0.75 s` (`2,048` hit) | `34.77 tok/s` | `28.8 ms` | `62.93 tok/s` | `True` |
| **`8K`** | `10,140` | `1,767.2 tok/s` | `5.74 s` | `1.27 s` (`8,192` hit) | `34.96 tok/s` | `28.6 ms` | `54.20 tok/s` | `True` |
| **`16K`** | `20,222` | **`1,785.8 tok/s`** | `11.34 s` | `1.23 s` (`18,432` hit) | `34.77 tok/s` | `28.8 ms` | `44.18 tok/s` | `True` |
| **`32K`** | `39,863` | `1,774.8 tok/s` | `22.48 s` | `0.88 s` (`38,912` hit) | `32.64 tok/s` | `30.6 ms` | `45.51 tok/s` | `True` |
| **`64K`** | `81,517` | `1,756.5 tok/s` | `46.45 s` | `1.24 s` (`79,872` hit) | `34.76 tok/s` | `28.8 ms` | `50.15 tok/s` | `True` |
| **`128K+`** | **`163,970`** | **`1,704.3 tok/s`** | `96.30 s` | **`0.48 s`** (`163,840` hit) | **`34.88 tok/s`** | **`28.7 ms`** | **`50.97 tok/s`** | `True` |

### Vision E2E, Cut-In & Runtime Health (120W)

- **Vision E2E (`1680×1050` PNG, WMMA v3)**: `1×` cold TTFT **`1.55 s`**, `1×` ViT row-cache hit on KV miss **`0.79 s`**, `3×` cold burst TTFT **`4.01 s`** (**`1.34 s/img`**).
- **Short-Request Cut-In**: Fired `+2.5 s` into an `81.5K` cold prefill (`46.66 s` total) → short request achieved **`2.13 s` TTFT** (`2.30 s` wall) with zero errors.
- **FITQ Kernel Micro-Optimizations (`01c579640` → `33beb4fa9`)**: `fitq_linear.hip` `pre_t4_256`/`128` WMMA `bv` double-buffering (`lgkm1=12`), `tf_ds_lds_sync`, and branchless finite BF16 RNE (`cmp_u=0`); `FqlDecDot4Loop` & `fitq_moe.hip` `AccumulateRowDirectT3` SMEM load chunking (eliminating K-loop SGPR spills and restoring `dec_t4_bf16_rope` `3 → 4 blks/MP` occupancy); TP2 `down_pre` `bk1=36`, bit-shift `gateup_pre` LDS indexing, and overlapped `WmmaChunkT3` LDS loads (`8K`–`64K` cold prefill **`+5.8` to `+13.3 tok/s`**, `64K` TTFT **`-0.36 s`**, `164K` AR **`34.88 tok/s`**).
- **Thinking Auto Soft-Cut (No Explicit Budget)**: Verified on OpenAI `/v1/chat/completions` (JSON + SSE), `/v1/responses`, and Anthropic `/v1/messages` (`thinking.type=adaptive`) — when `thinking_budget` is omitted/`null`/`0`, `resolveThinkBudget` reserves `min(max_tokens / 4, 2048)` answer tokens (`budget=soft`), injects the newline-snapped wrap-up cue, and emits a complete final answer (`0` empty replies).
- **Memory & Reliability**: `Expect: 100-continue` → `HTTP 200 OK`, Arena VRAM `4.23 GiB` (`rank 0`) / `4.31 GiB` (`rank 1`, `-49.8 MiB/node` saved), GPU GTT `110.7 / 109.5 GiB`, RDMA `rx_lost_frames Δ = 0` across all 8 rails (`node0` & `node1`), `run_gpu_tests.sh` (`smoke`/`abi`/`glue`) & `test_doctor.py` (`24/24`) all passing.

---

## 3. Historical Ultra-Long Context (`70K` → `510K`) & Wave 1/2 Progression (`9b647dd18`)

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

## 4. Historical Phase 9D TCP vs. 80G RDMA (`120W` / `140W` GTR9 Boost) Reference Table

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

## 5. Historical Context Scaling (`0K`–`153K`, `1032ff889`)

Measured with `temperature=0`, non-repeating real Zig/HIP source files, unique nonce per prompt (`cached_tokens = 0`), `B=1`, pure Autoregressive (`"draft": false`) and native lossless **DSpark MTP** (`"draft": true`) on **Latest `deploy 1032ff889f51` (`kit f59149a5f2f1`, Wave 1+2 + H2D hoisting + Vision WMMA v2, 80G RDMA + `amd_iommu=off`, 120W Balanced, `wide --unbound`, `THINKING=0`)**:

| Context Depth (`N`) | Cold Prefill `pp` (`tok/s`) | Cold `TTFT` | Pure AR `tg128` (`draft=off`) | `TPOT` (AR) | Native DSpark MTP `tg128` (`draft=on`) | Notes (`AR==MTP` 0-bit SHA) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`0K`** *(44–70t)* | — | **`0.192 s`** | **`35.33 – 35.37 tok/s`** | **`28.3 ms`** | **`90.44` (`128t`) / `85.30` (`400t`) / `50.63` (KR)** | `89.6%` (`128t` code, `5.33 tok/rnd`, `sha_eq=True`) · `57.5%` (KR `200t`) |
| **`2K`** *(2,367–2,644t)* | **`1,490 – 1,539 tok/s`** | **`1.59 – 1.72 s`** | **`34.19 – 34.34 tok/s`** | **`29.1 ms`** | **`51.02 tok/s`** (`54.8%` acc) | Repeating `prefill_2k` (`2,033t`): **`1,879.6 tok/s`** (`1.082 s` @ 120W); `sha_eq=True` |
| **`8K`** *(9,466t)* | **`1,784.8 tok/s`** | **`5.30 s`** | **`32.73 tok/s`** | **`30.6 ms`** | **`57.14 tok/s`** (`63.6%` acc) | Warm-prefix TTFT: **`0.93 s`** (`8,192t` cached); `sha_eq=True` |
| **`16K`** *(18,945t)* | **`1,813.7 tok/s`** | **`10.45 s`** | **`34.16 tok/s`** | **`29.3 ms`** | **`58.21 tok/s`** (`62.9%` acc) | Warm-prefix TTFT: **`0.64 s`** (`18,432t` cached); `sha_eq=True` |
| **`32K`** *(36,991t)* | **`1,798.0 tok/s`** | **`20.57 s`** | **`34.08 tok/s`** | **`29.3 ms`** | **`64.07 tok/s`** (`75.4%` acc) | Warm-prefix TTFT: **`1.52 s`** (`34,816t` cached); `sha_eq=True` |
| **`64K`** *(75,237t)* | **`1,795.0 tok/s`** | **`41.92 s`** | **`33.97 tok/s`** | **`29.4 ms`** | **`57.61 tok/s`** (`69.0%` acc) | Only `-3.9%` AR vs `0K`; `70K` rep Engram-hit ceiling: **`2,127.7 tok/s`** (`32.91 s`); `sha_eq=True` |
| **`128K+`** *(152,684t)* | **`1,753.3 tok/s`** | **`87.08 s`** | **`34.09 tok/s`** | **`29.3 ms`** | **`57.70 tok/s`** (`71.0%` acc) | Only **`-3.6%` AR vs `0K`** (sub-30 ms at 153K!); warm TTFT **`0.99 s`** (`151.6K` cached); `sha_eq=True` |

- **4-Stream Heterogeneous Parallel (`4×200t`, `1032ff889`, 120W)**: `800` tokens in `9.25 s` → **`123.31 sum tok/s` / `86.48 agg tok/s`**.
- **0-bit Parity**: `AR == MTP` `token_sha` matched **`7/7` (`100%`)** across `0K` through `153K`.

---

## 6. Vision Tower Acceleration (`gfx1151` BF16 WMMA v3 + CPU Pipeline — `d850bd0ac` → `f177795f9`)

Native RDNA3.5 BF16 WMMA (`v_wmma_f32_16x16x16_bf16`) kernels (`tf_ds_vision_linear_wmma` 2-stage ping-pong XOR-swizzled LDS + DPP `xor1` 32-bit coalesced epilogue, fused `tf_ds_vision_linear_add_wmma`, `tf_ds_vision_attention_wmma` `QT=128` at `191 VGPRs / 0 spills / 8 waves/SIMD` with conflict-free `ks ^ dj` `sVt` & bijective `sP` LDS swizzles + vectorized auxiliary kernels) + RoPE grid caching + zero double-prepare on `IMAGE_MEMO` miss + 1 MiB image frames + same-request cache dedupe + `IMAGE_ROWS_CACHE_MIB=512` (**0 MiB extra GPU memory**):

### Real-Weights 32-Layer ViT + Aligner (`tf-dsv41-vision-check --bench`, Same-Box 120W Quiet A/B)

| Resolution (Patches / Tokens) | Scalar Ref | WMMA v2 (`71094098e`, 120W A/B) | **WMMA v3 (`d850bd0ac`, 120W A/B)** | Speedup vs v2 / Scalar | Accuracy / Determinism |
| --- | ---: | ---: | ---: | ---: | --- |
| `small-644×462` *(1,518p / 189t)* | `274.6 ms` | `73.4 ms` | **`70.9 ms`** | **`-3.4%` / `3.87×`** | `cos=0.999844`, `rmse=0.0007`, `det=true`, `bad=0` |
| `hd-1280×720` *(4,784p / 578t)* | `1,206.8 ms` | `306.6 ms` | **`293.3 ms`** | **`-4.3%` / `4.11×`** | `cos=0.999780`, `rmse=0.0008`, `det=true`, `bad=0` |
| **`fhd-1680×1050`** *(8,280p / 962t)* | `2,866.6 ms` | `709.7 ms` | **`675.0 ms`** | **`-4.9% (-34.7 ms)` / `4.25×`** | **`cos=0.999703`**, `rmse=0.0009`, `det=true`, `bad=0` |
| **`square-1302×1302`** *(8,649p / 994t)* | `3,109.5 ms` | `758.6 ms` | **`720.0 ms`** | **`-5.1% (-38.6 ms)` / `4.32×`** | **`cos=0.999688`**, `rmse=0.0009`, `det=true`, `bad=0` |

### Audit Packs 1–4 Live 2-Node Progression (`f171073a` → `d850bd0ac`, `wide --unbound`, 120W Quiet)

| Stage / Deploy Commit | `Expect: 100-continue` | `Code 128t` MTP / AR | `Par4 160t` (agg / sum) | Cold Prefill `21.1K` | Vision `3× 1680×1050` Cold TTFT | 0-bit SHA (`AR==MTP` / `B4==B1`) |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| Stage 0 Baseline (`f171073a2856`) | FAIL (`100`, rc=28) | `62.08` / `35.47` | `84.47` / `120.8` (`7.58 s`) | `1,809.0 tok/s` | `3.886 s` (`1.30 s/img`) | Baseline (`2/4` B4==B1) |
| Pack 1 P0 Safety (`46cb512a8`) | **PASS (`200`)** | `61.73` / `35.42` | `86.76` / `123.9` | `1,817.9 tok/s` | `3.815 s` (`1.27 s/img`) | `AR==MTP` 100% |
| Pack 2 P1 Parity (`71094098ec8b`) | **PASS (`200`)** | `61.94` / `35.38` | `86.83` / `121.8` (`7.37 s`) | `1,813.8 tok/s` | `3.954 s` (`1.32 s/img`) | `AR==MTP` 100% |
| Pack 3 Perf (`c8178daccd92`) | **PASS (`200`)** | `61.28` / `35.43` | `85.40` / `121.6` (`7.49 s`) | `1,812.8 tok/s` | `3.851 s` (`1.28 s/img`) | `AR==MTP` 100% |
| Pack 4 (`d850bd0ac66a`) | **PASS (`200`)** | `61.41` / `35.39` | `86.71` / `123.8` (`7.38 s`) | `1,817.7 tok/s` | `3.852 s` (`1.28 s/img`) | `AR==MTP` 100% |
| FITQ/RDMA Tuning (`d5c3aa00c212`) | **PASS (`200`)** | `63.27` / `36.10` | `88.38` / `126.8` (`7.24 s`) | `1,770.4 tok/s` | `3.928 s` (`1.31 s/img`) | `AR==MTP` 100% |
| **FITQ/RDMA Audit S1–S3 (`f177795f953a`)** | **PASS (`200`)** | `62.98` / `35.84` | `89.15` / `125.5` (`7.18 s`, +5.5%) | `1,779.7 tok/s` | `3.895 s` (`1.30 s/img`) | `AR==MTP` 100% & `B4==B1` `4/4` 100% |
| **FITQ ISA Opt S1–S3 (`33beb4fa9993`)** | **PASS (`200`)** | **`62.46` / `35.79`** | **`88.69` / `125.6` (`7.22 s`)** | **`1,774.6 tok/s`** | **`3.914 s` (`1.30 s/img`)** | **`AR==MTP` 100% & `B4==B1` `4/4` 100%** |

- **FITQ/RDMA Audit & Codebase Deduplication (`f177795f953a` / `kit 5e6bb598028c`)**: **`108/108`** native HIP kernels at **`0` scratch spills** (`isa-lint: 0`, `bit_cast: 0`, `fitq.moe.rot_in_route 62 → 61 VGPR`), **`-3,645` net LOC** removed (EXL3/world4/ring2d/dead-kernel purge + HIP/Zig/Relay/Monitor/Shell deduplication), **`-49.8 MiB/node`** (`~100 MiB` cluster-wide) Arena VRAM saved (`4,676.8 → 4,624.6 MiB` on rank 1), chunked Phase-1 Engram RDMA gather (`0` host fallback), and **`m <= 20` decode path** restoring **4/4 `100%` true `B=4 == B=1` 0-bit batch invariance** while hitting **`89.15 agg tok/s`** on `Par4 160t`.
- **1-Pass Build & Zero-Spill Kit (`d850bd0ac66a` → `f177795f953a`)**: `tf_ds_fitq_head_plain8` at `120 VGPR` (`+20%` wave occupancy, all `80` `v_dual_fmac_f32` preserved), incremental `hipcc` rebuild **`~20 s → 4.3 s`**, ViT WMMA v3 `square-1302` **`717.7 ms` (`4.33×` vs scalar)**, `fhd-1680×1050` **`675.0 ms` (`4.25×`)**.

### Live 2-Node Cluster E2E (`wide --unbound`, `1680×1050` PNG, `THINKING=0`)

| Workload | WMMA v1 (`8b7499724`) | **WMMA v2 + Pipeline (`1032ff889`)** | `rank0.log` ViT Encoder Time |
| --- | ---: | ---: | --- |
| 1× `1680×1050` visual accuracy (3-color flag) | `1.73 s` | **`1.74 s`** | `663 ms` (exact 3-color identification) |
| **Cold 10× `1680×1050` burst** (`9,646` prompt tok) | `12.82 s` (`1.28 s/img`) | **`12.06 s` (`1.21 s/img`)** | `6,576 ms` (`657.6 ms/img`, 0 double-prepare + RoPE cache) |
| **Repeat 10× `1680×1050` on KV miss** (`/compact` / new prefix) | `~12.8 s` | **`5.18 s` (`0.52 s/img`)** | **`22 ms`** (`image_memo hits=10`, `encoder cached=10` — **299× ViT skip**) |

---

## 7. Interconnect Options & Physical Topology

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
