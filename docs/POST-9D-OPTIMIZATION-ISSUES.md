# Post-Phase 9D 최적화 이슈 트래커 (`5ecbb9c08c0a` 기준)

> **기준 실측**: 2026-12-19, `2 × Beelink GTR9 Pro (gfx1151)`, `120W` 정숙 (`thermal=off`), `wide --unbound` (`524K / 2M pool / 4 streams`), `40G+40G` USB4-over-RDMA (`amd_iommu=off`), `deploy 5ecbb9c08c0a` / `kit 615eadfdd3ce`.
> - Stage 1 라이브 실측 (`L2_PREFETCH=1, GRAPHS=1`): `run 20261219T171811Z`
> - Stage 2 `rocprofv3 --kernel-trace` (`L2_PREFETCH=0, GRAPHS=1`, rank 1, `590,290` dispatches): `run prof5ecbb9c08_20261219T173903Z`

---

## 이슈 요약 보드

| ID | 우선순위 | 상태 | 제목 | 현재 실측 병목 | 예상 개선 여지 | 위험도 / 0-bit 영향 |
|---|---|---|---|---|---|---|
| **OPT-1** | **P0** | **`DONE` (`ad5ed6de2`)** | Engram 양 노드 NVMe 3중 비대칭 해소 (4K 정렬 + 비대칭 행 캐시) | `rank 1` 디스크 미스 `1.5~3.2×`, `node1` `4.25 KiB/IO` | `node1` `4.00 KiB/IO`·`avg_rd_ms -11%`(`2.68→2.38 ms`), I/O 편차 `2.04×→1.34×`, `143K` `-0.75s` | 0-bit SHA 100% 일치 (`7188a571ba5c`, `e0d3b5a616e7`) |
| **OPT-2** | **P1** | **`DONE` (`0d8988002`)** | 초장문 `O(L²)` 인덱서 `aux_index_rows_h32_d128` 커널 최적화 | `256K 12.20s (8.5%, 3위)`, `VGPR=247 (5w/SIMD)`, RFO+MALL 스래시, 대형 행 테일 웨이브 | 단독 `1.09~1.30×` (`42.8~45.0 TFLOP/s`, 실리콘 피크 `52.65 TFLOP/s`의 `81~85%`), E2E `280K 1,780.3 tok/s` (`286.7K` 환산 `-1.98s`, `524K` 외삽 `-6~6.5s`) | 0-bit SHA 100% 일치 (`e0d3b5a616e7`, `7188a571ba5c`, `207398c96af1`), 19/19 구/신 0-bit 동치 |
| **OPT-3** | **P2** | **`DONE` (`05768a458`)** | 초장문 인덱싱 후단 `aux_gather_tiles` + `aux_topk_i64` 개선 | `256K` 합계 `3.30 s` (`gather 1.65s` + `topk 1.58s` + `_topk_finish 0.07s`), 5-커널 파이프라인 + `cand` `35~109 MiB` DRAM 왕복 | 단일 융합 `aux.topk_pruned` 단독 `2.47~3.03×+`(디코드 `1.94×+`), 직접 `topk_i64` `1.18~1.23×`; E2E `140K` **`1,899.8 tok/s (-0.94s)`**·`280K` **`1,791.7 tok/s (-0.99s)`** (`OPT-2+3` 합계 `-3.4s / +38.3 tok/s`)·`280K` 디코드 `67.43 tok/s` | 0-bit SHA 100% 일치 (`e0d3b5a616e7`, `7188a571ba5c`, `207398c96af1`), 22/22 구/신 `.hsaco` 0-bit 동치 |
| **OPT-4** | **P2** | **`DONE` (`91fc7c832`)** | 간헐적 `>20 ms` 커널 아웃라이어 & 디코드 `>1 ms` RDMA 스파이크 원인 규명 | `256K` `>20ms` 6건(`444 ms`), `W1/W2` 디코드 `>1ms` RDMA `20~21건` | **원인 100% 규명**: 비프로파일 실측 `>75ms` 아웃라이어 `0건` (`rocprofv3` 플러시/오버헤드 + L1 콜드 NVMe `2.4~4.3 ms`); AIO 0-할당·해시 ½·`waitSend` 클럭 제거 적용 | 0-bit SHA 100% 일치 (`e0d3b5a616e7`, `7188a571ba5c`, `207398c96af1`) |
| **OPT-5** | **P3** | **`DONE` (`5aa3d0c6c`)** | 잔존 Triton 소형 커널 네이티브 HIP 전환 & HIP 커널 미세 최적화 | 프리필 `_hc_partial` `0.995s` + `_engram_gate` `0.597s`; `index_rows_pooled` `245 VGPR`, `gather_rows` 바이트 복사 | `hcPre→aux.hc_mix_pf`(`1.78×`), `aux.engram_gate`(`76 VGPR`, `rows>256` NT, `1.14~1.31×`), `index_rows_pooled` `245→210 VGPR`(+50% 점유), `gather_rows` `1.78×`; E2E `69.9K` **`1,953.3`**·`139.9K` **`1,904.0`**·`279.9K` **`1,798.6 tok/s (-0.61s)`** | 0-bit SHA 100% 일치 (`e0d3b5a616e7`, `7188a571ba5c`, `207398c96af1`), `run_gpu_tests` 3/3 |
| **OPT-6** | **P1 (Wave 2 #1)** | **`DONE` (`4ceb817d1`)** | Engram 2/3/4-gram 헤드 인터리브 샤딩 (근본 균형화) | `rank 0` 2-gram 8개 vs `rank 1` 4-gram 8개 편중 (`real_code 145K` `1,671 tok/s`, `coll_collect` L1/L14 `~2.24s`) | 기동 시 `engram_wkv` `K=[1024..2048)` 25.8 MiB RDMA 1회 스왑(`TF_DS_ENGRAM_SHARD=interleaved`)으로 IOPS **`1.00×` 완전 대칭** + 4/4 **0-bit SHA 일치** 달성; 단 현재 클러스터는 `node1` NVMe가 `1.67×` 빠르고 `engramReadAheadAll`이 46레이어로 은폐해 기본값은 `contiguous` 유지(대칭/`node1` 저속 클러스터용 옵트인 제공) | 0-bit SHA 100% 일치 (`ed8503b17ca0`, `60a0718fbc4a`, `a87a2bae307f`, `565339bc4d33`) |
| **OPT-7** | **P3** | **`DONE` (`91fc7c832`)** | 유지보수 정리 + 코드베이스 전수 데드/중복 코드·버그·호스트 핫패스 최적화 | 프록시↔릴레이 ~160줄 중복, `prefill_rate` 새치기 대기 포함, `engram_cache` `row_base` 경계 누락, AIO 배치당 5회 힙 할당, 데드 코드 다수 | `relay/protocol.py` 통합, `job.fill_ns` 보정, `engram_cache.hasRow` 버그 수정, AIO 0-할당, `hashesRange` 나눗셈 ½, 데드 코드 정리 (**순 `-36` LOC**, 신규 단위 테스트 3종 포함) | 0-bit SHA 100% 일치, `test_relay` 5/5 + 호스트/GPU 테스트 전수 통과 |
| **OPT-8** | **P1 (Wave 2 #2)** | **`DONE` (`d510b998b`)** | FITQ MoE 프리필 GEMM 심층 최적화 (`fitq_gateup_pre_t3` + `fitq_down_pre_t3` + `fitq_combine`) | 최신 트레이스 합계 **`39.0%` (`61.6 s`)**: `gateup_pre` `23.1%` + `down_pre` `13.4%` + `combine` `2.5%` | 루프라인 실증: `gateup_pre`/`down_pre`는 이미 LPDDR5X 대역(`238.7 GB/s`)의 **85~95%(`190~200 GB/s`) 포화**; `fitq_combine` 언롤 `top_k==6` MLP + `rows>256` NT 스트리밍으로 **`1.020×` (`228 GB/s`)** 적용 | 0-bit SHA 100% 일치, `28 VGPR`, `0 spills`, `0 flat` |
| **OPT-9** | **P1 (Wave 2 #3)** | **`DONE` (`9b647dd18`)** | FITQ/FP8 Linear 프리필 GEMM 심층 최적화 (`fitq_lin_pre_t4_*` + `fp8_gemm_wmma_*`) | 최신 트레이스 합계 **`22.5%` (`35.4 s`)**: `fitq_lin_pre_128` `13.1%` + `fp8_gemm_128` `9.4%` | `fp8.hip` **FP16-trick E4M3 디코더 + 32KiB 32-bank XOR + 256t 2×4**(**`+11.5%~+27.5%`**, 평균 **`+17.5%`**); `fitq_linear.hip` **`BM=256, BK=64` (`pre_t4_256_*`)** + `pre_t4_128_*` 파이프라이닝(**`+1.8%~+10.1%`**) → E2E `140K` **`1,928.4` (`-1.64s`)**·`190K` **`1,759.8` (`-2.00s`)**·`280K` **`1,829.2 tok/s` (`-2.60s`)**·`single_code_160` **`75.4 tok/s`** | 0-bit SHA 100% 일치 (4/4), `0 spills`, `0 flat`, `run_gpu_tests` 3/3 |
| **OPT-10** | **P2 (Wave 2 #4)** | **`DONE` (`20261220T070749Z`)** | `524K` 풀 컨텍스트 & 장시간 복합 스트레스 테스트 | `524K` 실전 프리필/디코드·메모리 헤드룸·복합 부하 미실측 | **`509.7K` 콜드 프리필 `300.8s (1,694.4 tok/s)`**·**`509.7K` 웜 디코드 `47.34 tok/s` (`99.65%` 캐시 히트)**·최소 가용 RAM `n0 6.3G / n1 5.7G`·`128K` 중 2회 인터럽트 새치기(`TTFT 1.45s/1.79s`) & `40K` 강제 중단 + 4세션 복구 무오류·**RDMA 유실 `0/0`** 입증 | 검증 완료 (오류 0건, 누수 0, RDMA 유실 0/0) |

---

## 상세 이슈 명세

### OPT-1: Engram 양 노드 NVMe 3중 비대칭 해소 (4K 정렬 + 랭크별 비대칭 행 캐시) — **`DONE` (`ad5ed6de2`)**

- **현상 및 실측 근거**:
  - 실운용 `pi agent` 세션(`20261219T150209Z`, `53.5M` lookups): `rank 0` 캐시 히트 **`77.5%`** (`disk_rows 17.9%`, `9.56M`) vs `rank 1` 캐시 히트 **`64.8%`** (`disk_rows 29.6%`, `15.83M` — **`1.65×`**)
  - 실운용 `pi agent` 세션(`20261219T163808Z`, `7.54M` lookups): `rank 0` **`64.6%`** (`disk_rows 27.5%`) vs `rank 1` **`49.9%`** (`disk_rows 41.8%` — **`1.52×`**)
  - Stage 1 콜드 벤치(`20261219T171811Z`, `17.95M` lookups): `rank 0` **`73.6%`** (`4.46M IOs / 17.4 GiB`, `4.40 ms/IO`) vs `rank 1` **`18.7%`** (`14.23M IOs / 59.1 GiB`, `2.67 ms/IO` — **`3.19×` IOs / `1.93×` 총 I/O 대기**)
  - Stage 2 `rocprofv3` (`W6 256K`): `tf_ds_coll_collect` 전체 `6.42 s` 중 **`1,006건 (2,654.5 ms, 41.3%)`**이 `>1 ms` 스파이크이며, **`L1/L14` `engramHalves` 교환 `500회` 중 `498회`**가 `>1 ms` 스파이크(`2.24 s`)를 유발.
- **근본 원인 (3중 비대칭)**:
  1. [zig/src/families/dsv41/engram.zig](../zig/src/families/dsv41/engram.zig): `engram_max_ngram_size=4, engram_heads=8`로 총 **24개 컬럼**이며, TP2 분할이 `rank 0` = **`2-gram 8개 + 3-gram 4개`**, `rank 1` = **`3-gram 4개 + 4-gram 8개`**로 되어 있어 카디널리티가 압도적으로 큰 **4-gram 8개가 전부 `rank 1`에 집중**됨.
  2. `node1` `/home/ubuntu/models/tf-port/fitq-1214/engram/engram_fitq.json`: `model.fitq` 내부 비정렬 오프셋(`base_w % 4096 = 192 / 2176`)에서 직접 읽어 `O_DIRECT` 읽기의 `6.25%`가 8 KiB(2페이지)를 읽음 (`4.25 KiB/IO` vs `node0`의 `4.00 KiB/IO`).
  3. 양 노드 NVMe 모델 차이 (사용자 환경마다 상이할 수 있는 HW 요인): `node0` `KLEVV CRAS C730 2TB` (`4.33~4.54 ms/IO`) vs `node1` `Samsung PM981a 1TB` (`2.67→2.38 ms/IO`).
- **적용 내역 (`ad5ed6de2`)**:
  1. **OPT-1A (`row_base` + 4K 정렬 추출)**: [engram_io.zig](../zig/src/families/dsv41/engram_io.zig), [engram_aio.zig](../zig/src/families/dsv41/engram_aio.zig), [engram_cache.zig](../zig/src/families/dsv41/engram_cache.zig)에 선택적 `row_base` 지원 추가 + 단위 테스트. [extract_engram_rank.py](../tools/dsv41-hip/extract_engram_rank.py)로 `node1`에 `rank 1` 전용 구간(`[192,001,740..384,006,168)`, `[192,007,016..384,016,682)`, `92.27 GiB`)만 `base_w=0, base_s=0` 4K 정렬로 추출 (`node1` 디스크 여유 `158 GiB` 확보, 원본 백업 보존).
  2. **OPT-1B (랭크별 비대칭 행 캐시)**: [model.zig](../zig/src/families/dsv41/model.zig), [serve_lib.sh](../tools/dsv41-hip/serve_lib.sh), [llm.sh](../tools/dsv41-hip/llm.sh)에 범용 `ENGRAM_ROW_CACHE_MIB_R0` / `ENGRAM_ROW_CACHE_MIB_R1` 지원 추가(기존 자동 OOM 헤드룸 클램프 유지). 기본값 `R0=256 MiB / R1=1536 MiB` (`6.09M` 슬롯, `node1` 실가용 `8.11 GiB`, `node0` `6.91 GiB`).
- **A/B 실측 결과 (`run 20261219T180241Z`, `120W`, `L2_PREFETCH=1`)**:
  - **0-bit SHA 패리티**: `first_light` `e0d3b5a616e7`, `single_code_160` `7188a571ba5c` (`rounds=37, acc=123/167`), 장문 4종 `207398c96af1` **전수 일치**.
  - **`node1` NVMe 정렬 효과**: `KiB/IO` **`4.25 → 4.00 KiB/IO`**(8K 경계 읽기 `0%`), `avg_rd_ms` **`2.680 → 2.384 ms` (`-11.0%`)**.
  - **양 노드 I/O 편차 축소**: `n1 / n0` `read_ios` **`3.19~3.30× → 2.55×`**, 총 I/O 대기(`rd_ms_sum`) **`1.93~2.04× → 1.34×`**.
  - **콜드 프리필 속도**: `71.6K` `1,934.3 → 1,933.3 tok/s`, **`143.2K` `77.23s (1,854.3) → 76.48s (1,874.1 tok/s, -0.75s / +1.07%)`**, `286.5K` `163.85s (1,748.8) → 163.51s (1,753.4 tok/s, -0.34s)`.
  - **추가 관측 (OPT-6 근거)**: 엔트로피가 높은 **실제 Zig 소스코드 `145.1K` 콜드 프리필**은 `86.83s (1,670.7 tok/s)`로 합성 텍스트(`1,874 tok/s`) 대비 `~10.3s` 느려, 고엔트로피 코드·느린 NVMe 환경에서는 4-gram 편중(OPT-6)과 `node0` 측 NVMe I/O가 여전히 의미 있는 변수임이 실증됨.

---

### OPT-2: 초장문 `O(L²)` 인덱서 `aux_index_rows_h32_d128` 커널 최적화 — **`DONE` (`0d8988002`)**

- **현상 및 실측 근거**:
  - `64K` (`64,109t`): `283 calls`, `0.856 s` (`2.6%`)
  - `128K` (`128,186t`): `931 calls`, `3.124 s` (`4.6%`, `3.65×`)
  - **`256K` (`256,298t`)**: `3,338 calls`, **`12.196 s` (`8.5%`, 전체 3위 커널 — `sparse_attn 9.85s` 및 `fp8_gemm 9.93s` 추월!)** (`3.90×`, 순수 `O(L²)`)
  - `524K` 외삽: **`~49~51 s` (`~15%`)**
- **실리콘 루프라인 및 ISA 진단 (`gfx1151`, `120W` PPT)**:
  - 순수 BF16→FP32 WMMA 실리콘 하한 실측: **`52.65 TFLOP/s`** (`139×120,000` = `136.64 GFLOPs` 기준 **`2,595.2 µs`**; `40 CU × 512 FLOPs/clk × 2.57 GHz`). 기존 `aux_index_rows_h32_d128`은 `VGPR=247` (`5 waves/SIMD = 2 WGs/WGP`), `3,127 insns`, 캐시드 `a.out` RFO(`~133 MiB` `ch.keys`가 32 MiB MALL 스래시), `fmaxf` 이중 `v_max_f32`, `ds_bpermute` 리덕션, 대형 행(`1024×16384` `grid=(128,1)` `eff60=71.1%`) 테일 웨이브로 인해 `~35~38 TFLOP/s` (`~70%` 효율)에 머물러 있었음.
  - `RT=16 (block=512)`·프리-디퀀트 BF16 K·`J2` 4-누산기·`sched_barrier` 더블버퍼링 등 8차 어블레이션을 거쳐, **`RT=8` 6-wave 점유율 + 경량 LUT 디코드 + NT store + 와이드 그리드**가 전 입력 형태에서 무회귀 최적임이 실증됨.
- **적용 내역 (`0d8988002`)**:
  1. [aux_index.hip](../zig/kernels/hip/dsv41/aux_index.hip): `fp4x4_e8`(14 insns)을 스케일당 1회 생성하는 8-엔트리 바이트 LUT **`fp4x4_lut`(7 insns, 2× 감소, 4,016 조합 전수 0-bit 증명)** + 4-VGPR 스트리밍 LDS 저장 + `#pragma nounroll` 극단 스케일 폴백으로 교체 (`VGPR 247 → 217~220`, `5 → 6 waves/SIMD = 2 → 3 WGs/WGP`, `0 scratch`, `0 flat`, 명령어 수 `3,127 → 1,727 insns (-44.8%)`).
  2. `a.out` 쓰기에 `__builtin_nontemporal_store` 적용(`ch.keys` RFO 및 MALL 축출 제거, `~2 MiB` `tmax`는 캐시 유지), `__shfl_xor(16)` → 1사이클 무-LDS `__builtin_amdgcn_permlanex16`, `fmaxf(x,0)` → 단일 `v_max_f32 %0, 0, %1` 적용 (`index_rows`, `index_rows_pooled`, `index_dec` 일괄 반영).
  3. [registry.json](../zig/kernels/hip/dsv41/registry.json), [tri_aux.zig](../zig/src/families/dsv41/tri_aux.zig), [tri_index.zig](../zig/src/families/dsv41/tri_index.zig), [hip_load.zig](../zig/src/families/dsv41/hip_load.zig): 핫 프리필 경로(`flags == 3`, keys+tmax) 전용 **`aux.index_rows_kt`**(`217 VGPR`) 추가(구 킷 폴백 유지) 및 `indexGrid` 와이드 웨이브 분할(`240 → 최대 512 WGs`, 단 `nt/splits ≥ 32` 유지) 적용.
- **검증 및 A/B 실측 결과 (`run 20261220T034202Z`, `120W`, `L2_PREFETCH=1`)**:
  - **정합성**: 호스트 단위 테스트·`lint`/`isa-lint`·`run_gpu_tests.sh` 3/3 통과, 구/신 `.hsaco` 4개 커널 19건(극단 스케일 `0,1,2,252,253,254` 포함) **0-bit 완전 일치**, 라이브 SHA **`e0d3b5a616e7`**(`first_light`)·**`7188a571ba5c`**(`single_code_160`, `74.42 tok/s`)·**`207398c96af1`**(장문 3종) 전수 일치.
  - **커널 단독 벤치마크**: `1024×16384` `3,972 → 3,058 µs` (**`1.30×`**, `45.0 TFLOP/s`, 실리콘 피크의 `85.5%`), `2048×8192` `3,235 → 2,826 µs` (**`1.14×`**), `512×32768` `3,722 → 3,280 µs` (**`1.14×`**), `256×65536` `3,729 → 3,257 µs` (**`1.14×`**), `139×120000` `3,574 → 3,194 µs` (**`1.12×`**, `42.8 TFLOP/s`, 실리콘 피크의 `81.2%`), `37×4099` `47.9 → 46.2 µs` (**`1.04×`**, 소형 무회귀).
  - **라이브 E2E 콜드 프리필**: `69.9K` `36.071s` (`1,939.2 tok/s`, vs OPT-1 `1,933.3`), `139.9K` `74.599s` (`1,875.5 tok/s`, vs OPT-1 `1,874.1`), **`279.9K` `157.211s` (`1,780.3 tok/s`, vs OPT-1 `286.7K 1,753.4 tok/s`, `+26.9 tok/s` / `+1.53%`, 동일 `286.7K` 환산 `-1.98 s`로 `O(L²)` 예측치 `-1.98 s`와 일치; `524K` 외삽 `-6.0~6.5 s`)**.

---

### OPT-3: 초장문 인덱싱 후단 `aux_gather_tiles` + `aux_topk_i64` 개선 — **`DONE` (`05768a458`)**

- **현상 및 실측 근거 (`prof_5ecbb9c08` 분해)**:
  - `128K`: `aux_gather_tiles` `0.553 s` (`646회`) + `aux_topk_i64` `0.601 s` (`1,568회`) + `_topk_finish` `0.026 s` = `1.180 s`
  - `256K`: `aux_gather_tiles` **`1.652 s`** (`3,052회`) + `aux_topk_i64` **`1.579 s`** (`6,368회`) + `_topk_finish` `0.068 s` = **`3.299 s` (`2.28%`)**
  - 전체 W1..W8 합계 `4.851 s`의 세부 원인:
    1. `topkSelectPruned`가 5개 커널(`topk_i64(tmax) → _topk_finish(tpos) → gather_tiles(cand) → topk_i64(cand) → _topk_finish(out)`)을 순차 실행하며 행 블록당 `35~109 MiB`의 `bufs.cand`를 DRAM에 NT-쓰기 후 즉시 다시 읽는 **3× 중복 DRAM 왕복** 발생.
    2. `tf_ds_aux_topk_i64`가 8-bit(`256`-bin) LDS 히스토그램으로 4~8 패스를 돌며 ReLU 양수 점수의 좁은 지수 대역에 아토믹 충돌 집중(`164 GB/s` 정체).
- **적용 내역 (`05768a458`)**:
  1. [aux.hip](../zig/kernels/hip/dsv41/aux.hip) (`tf_ds_aux_topk_i64`, ABI 무변경): Pass 0을 **12-bit (`4,096`-bin) 광폭 히스토그램 + LDS 생존자 압축(`surv[4096]`) + `n ≤ 32,768` 정렬 16B `global_load_b128`** + `address_space(1)` 전역 포인터로 업그레이드 (`VGPR=100, SGPR=70, LDS=34,000B, Scratch=0, flat=0`). 중복 경계(`INT64_MIN` 패드 등) 폴백 유지.
  2. [aux.hip](../zig/kernels/hip/dsv41/aux.hip), [abi.h](../zig/kernels/hip/dsv41/abi.h), [registry.json](../zig/kernels/hip/dsv41/registry.json), [tri_aux.zig](../zig/src/families/dsv41/tri_aux.zig), [hip_load.zig](../zig/src/families/dsv41/hip_load.zig), [tri_index.zig](../zig/src/families/dsv41/tri_index.zig) (**`aux.topk_pruned`** / `tf_ds_aux_topk_pruned`, `BN=64`, `1 ≤ k ≤ 512`, 임의 `nt ≥ k`, `block=1024`):
     - 5-커널 파이프라인 전체를 **단일 1024-스레드 커널로 완전 융합** (`VGPR=126, SGPR=55, LDS=21,744B, Scratch=0, flat=0, st64=1`).
     - Stage 1 `tmax` 스트리밍(`kr[]` 레지스터 0) → 10-배리어 워프 셔플 `bitonic_sort_u32_fast(tpos_s)`(단조 증가 DRAM 읽기 + 단일 `fast_k512` 경계 검사) → Stage 2 16-타일/워프 `vbuf[16]` `global_load_b128` 레지스터 직독(`bufs.cand` DRAM 왕복 완전 제거) + 11-bit Pass-0 중첩 + `surv[2048]` LDS 압축 → Stage 3 `bitonic_sort_u32_fast(cols_s)` + `vis` 마스킹.
     - 프리필·디코드(`rows=1..16` 장문 포함) 모두 적용되며, 구 킷 또는 `k > 512`·`TF_DS_AUX=triton` 시 기존 5-커널 경로로 폴백 (`aux.gather_tiles` 호환 유지).
- **검증 및 A/B 실측 결과 (`run 20261220T041337Z`, `deploy 05768a4581e3`, `kit 195c48e64f48`, `120W`, `L2_PREFETCH=1`)**:
  - **정합성**: `test` + `test-dsv41-hip-host` 전수 통과(256/256), `lint` & `isa-lint`(101 functions, 0 issues), `run_gpu_tests.sh` 3/3 `exit 0`, 컴파일된 구/신 `.hsaco` **22/22 0-bit 동치**(직접 12건: `pads=39700`·`dup=40`·`n=k=1000`·`k=2048`·홀수 `n`; 융합 10건: `k=1,7,16,32,64,512`·`dead_pad`·`vis=0/5`·`Decode_4`·`256K`), 라이브 SHA **`e0d3b5a616e7`**(`first_light`)·**`7188a571ba5c`**(`single_code_160`, `73.85 tok/s`)·**`207398c96af1`**(장문 4회 전수) 일치.
  - **컴파일 `.hsaco` 단독 A/B** (구 3커널 기준, 2× `_topk_finish` 제외 하한): `direct topk_i64` `1024×16384` `753.2 → 610.4 µs` (**`1.23×`**) / `512×32768` `730.1 → 616.8 µs` (**`1.18×`**); `pruned` `140×120K` `672.2 → 222.2 µs` (**`3.03×+`**) / `280×65K` `1,231.4 → 464.7 µs` (**`2.65×+`**) / `65×256K` `277.5 → 112.4 µs` (**`2.47×+`**) / `Decode 4×120K` `53.7 → 27.7 µs` (**`1.94×+`**).
  - **라이브 E2E 콜드 프리필 & 초장문 디코드**:
    - `69.9K`: `36.071s (1,939.2) →` **`35.974s (1,945.8 tok/s, -0.10s)`**
    - `139.9K`: `74.599s (1,875.5) →` **`73.655s (1,899.8 tok/s, -0.944s / +1.30%)`**
    - `279.9K`: `157.211s (1,780.3) →` **`156.226s (1,791.7 tok/s)`** / 재측정 **`156.261s (1,791.5 tok/s)`** (`-0.985s`, `±0.02s` 재현성; 기준 `5ecbb9c08` 대비 `+42.9 tok/s / +2.45%`, `OPT-2+3` 합계 `-3.4s`)
    - `280K` 웜 디코드 (`279,961t`, `160t` 생성, `39` 라운드): **`67.43 tok/s`** 안정 완료.
  - **메모 (OPT-4 추적 연계)**: `140K`에서는 이론치(`-0.8~0.9s`)의 100%(`-0.94s`)가 실현된 반면 `280K` 후반부(`140K..280K`)는 이론치(`~-2.2s`) 대비 실측 `-0.99s`로 일부 격차가 관측됨. OPT-4 트레이스 시 실모델 점수 분포에서 `aux.topk_pruned`의 `cnt0 > 2048` 폴백 빈도와 `120W` STAPM 전력 분배 영향을 함께 확인 예정.

---

### OPT-4: 간헐적 `>20 ms` 커널 아웃라이어 & 디코드 `>1 ms` RDMA 스파이크 원인 규명 — **`DONE` (`91fc7c832`)**

- **진단 실측 구성**:
  1. `deploy 05768a4581e3` (OPT-3) 대상 `rocprofv3 --kernel-trace` (`run profopt3_20261220T043757Z`, `44 MB` CSV) + 10 Hz 실시간 GPU 텔레메트리(`sclk`, `pwr`, `temp`, `1,507` 샘플) 동시 수집.
  2. `rocprofv3`를 끈 순수 라이브 서버에서 라운드 지연 정밀 프로브(`greedy_200` 58라운드, `sample_200` 52라운드, `par4_160` 4스트림 동시 48~50라운드), `dmesg`, RDMA `hw_counters`(`rx_lost_frames`) 대조.
- **확정 결론 (100% 실증)**:
  1. **OPT-3 실모델 검증 부수 확인**: `279.8K` 실트레이스에서 `aux.topk_pruned`가 전수 `3,655`회(`gather_tiles` `0`회)를 **`1.020 s` (`avg 279.2 µs`, 후반부 `p50 = 237.6 µs`)**에 처리하여 인덱싱 후단 총 GPU 시간이 `~3.90 s → 1.164 s` (**`3.35×`, `-2.74 s`**)로 단축됨을 확인.
  2. **`W6` `>20 ms` 커널 아웃라이어 (`6~8건`, `~360~444 ms`)**:
     - `W6` 전체 구간 10 Hz GPU 텔레메트리: **`sclk = 2,252..2,411 MHz` (`med 2,380 MHz`, `<2,200 MHz` 샘플 `0건`)**, `pwr = 119.7/120.0 W`, `temp = 54..79 °C`. 열/전력 스로틀링 **`0건`**, `dmesg` 오류 **`0건`**, RDMA `rx_lost_frames = 0` (`1.747B` 프레임 무손실).
     - 실행마다 서로 다른 무작위 커널/시점에 발생하며, **`rocprofv3` HSA 트레이스 버퍼 플러시 + 경미한 KFD/MMU TLB 지터**(`156 s` 벽시계의 `<0.2%`)로 확정.
  3. **디코드 `>1 ms` `coll_collect` 스파이크**:
     - **비-`rocprofv3` 라이브 디코드에서 아웃라이어 `0건`**: `greedy_200` `p50=56.46 ms, max=64.03 ms (>75ms 0건)`, `sample_200` `p50=54.99 ms, max=67.27 ms (>75ms 0건)`, `par4_160` `p50=88.6 ms, max=104.8 ms` (`132.41 agg tok/s`).
     - `rocprofv3` 하에서는 `W1` 속도가 `73.85 → 70.01 tok/s` (`+118 ms` = `coll_collect` 스파이크 `88 ms` + 프로파일러 오버헤드 `~30 ms`)로 저하되며 스파이크가 `coll#6` (`L0 MoE` 직후, `L1 Engram` 직전)에 집중(`12/37` 라운드).
     - 진짜 런타임 요인은 Stretch 0(`L0` 단독 `~1.1 ms`) 동안 `L1 Engram` 콜드 NVMe 읽기(`2.4~4.3 ms`)가 겹치는 구간뿐이며(`L14` `coll#34`는 Stretch 1의 13개 레이어 `~15 ms`가 완전히 은폐해 스파이크 `0/37건`), 호스트 Engram 준비 지연을 줄이기 위해 **AIO 배치당 5회 힙 할당 제거(`engram_aio.zig`) + 해시 나눗셈 ½(`engram.zig`) + RDMA `waitSend` 클럭 제거(`rdma_core.zig`)**를 Batch B(`91fc7c832`)로 반영.

---

### OPT-5: 잔존 Triton 소형 커널 네이티브 HIP 전환 & HIP 커널 미세 최적화 — **`DONE` (`5aa3d0c6c`)**

- **실측 어블레이션 (채택 vs 폐기 기준)**:
  - **채택 (ROI 입증)**:
    1. `tri_basic.hcPre`의 Triton `_hc_partial` (`280K` `0.995 s`, `823회`, `avg 1,208.7 µs`) → 기존 네이티브 **`aux.hc_mix_pf(flags=0)`**로 라우팅 (단독 `1024행` `839.9 → 471.7 µs`, **`1.78×`**, 0-bit 청크 불변).
    2. Triton `_engram_gate` (`280K` `0.597 s`, `550회`, `avg 1,086.2 µs`) → 단일 패스 네이티브 **`aux.engram_gate`** (`tf_ds_aux_engram_gate_d5120`, `block=320`, **`VGPR=76, SGPR=19, LDS=360 B, Scratch=0, flat=0`**) 신규 구현. `V`를 행당 1회(vs 4×), `H`를 스트림당 1회(vs 2×)만 읽으며, MALL(32 MiB) 임계치 기준 **`rows > 256` 비임시(NT) / `rows ≤ 256` 캐시드** 분기 + 동일 리덕션 순서로 청크 불변성(`bad=0`) 확보 (`rows=128` `34.3 → 30.1 µs` **`1.14×`**, `rows=1024` `834.9 → 638.3 µs` **`1.31×`** 단독 / 콜드 DRAM `~1.7×`).
    3. [aux_hc.hip](../zig/kernels/hip/dsv41/aux_hc.hip): `aux.hc_mix_pf` 마지막 스텝 불필요 `FN` 프리페치 `wload` 가드 (`if (more || h < (KB / 64) - 2)`, 0-bit 동일).
    4. [aux_index.hip](../zig/kernels/hip/dsv41/aux_index.hip): `index_rows_body`에 `bool ALLOW_KEYS` 템플릿 파라미터 추가 후 `aux.index_rows_pooled`를 `ALLOW_KEYS=false`로 특수화 → **`VGPR 245 → 210` (`-35 VGPR`, `5 → 6 waves/SIMD = +50% WGP 점유율`)**, 0-bit 동일; `gather_tiles` 구식 주석 정리.
    5. [glue.hip](../zig/kernels/hip/dsv41/glue.hip): `tf_ds_glue_gather_rows`에 16B `uint4` 벡터 고속 경로 추가 (`rb=10240` `13.2 → 7.4 µs` **`1.78×`**, 0-bit 동일).
    6. [aux.hip](../zig/kernels/hip/dsv41/aux.hip) `compress2` `expf` 명시적 캐싱, [aux_attn.hip](../zig/kernels/hip/dsv41/aux_attn.hip) 미사용 데드 헬퍼 3개(`bf16_to_f32`, `e2m1`, `bf16_exact`) 삭제.
  - **폐기 (실측 ROI 미달로 불채택)**:
    - `_hc_post` (`hc_post_nt` `688.1 µs` vs Triton `698.1 µs` = `1.01×`, 천장 `~5 ms`), `glue.add2_bf16` (`1,125` vs `1,164 µs` = `1.03×`, 기존 이미 `225 GB/s`), `_hc_finish_s` (`3.9 µs/call`, 런치 지연 하한 `~2.5 µs`, W1 합계 `12.4 ms`), `aux.topk_indices` (`0.015 s`), `_bias` (31.56 MiB DRAM 대역 하한).
- **검증 및 라이브 E2E A/B 실측 (`run 20261220T051425Z`, `deploy 91fc7c832318`, `kit b3b017a56ceb`, `120W`, `L2_PREFETCH=1`)**:
  - **정합성**: `test` + `test-dsv41-hip-host` 전수 통과, `lint` (`18` files, `0` issues), `isa-lint` (`102` functions, `0` issues), `run_gpu_tests.sh` 3/3 `exit 0` (`receipt 20261220T050713Z`), `verify_batch_a` 구/신 `.hsaco` 전수 0-bit 통과(`fails=0`), RDMA `rx_lost_frames = 0 / 0` (`44,422` collectives 무오류).
  - **라이브 0-bit SHA 전수 일치**: `first_light` **`e0d3b5a616e7`**, `single_code_160` **`7188a571ba5c`** (`74.45 tok/s`, `rounds=37`), 콜드 장문 3종(`69.9K / 139.9K / 279.9K`) **`207398c96af1`**.
  - **누적 E2E 콜드 프리필 A/B 진전 (`120W`, `L2_PREFETCH=1`)**:

    | 단계 (커밋) | `~70K` 콜드 프리필 | `~140K` 콜드 프리필 | `~280K` 콜드 프리필 | `single_code_160` 디코드 |
    |---|---|---|---|---|
    | 기준 (`5ecbb9c08`) | `1,934.3 tok/s` | `1,854.3 tok/s` | `1,748.8 tok/s` | — |
    | OPT-1 (`ad5ed6de2`) | `1,933.3 tok/s` | `1,874.1 tok/s` | `1,753.4 tok/s` | `7188a571ba5c` |
    | OPT-2 (`0d8988002`) | `36.071s (1,939.2)` | `74.599s (1,875.5)` | `157.211s (1,780.3)` | `74.42 tok/s` |
    | OPT-3 (`05768a458`) | `35.974s (1,945.8)` | `73.655s (1,899.8)` | `156.226s (1,791.7)` | `73.85 tok/s` |
    | **OPT-4+5+7 (`91fc7c832`)** | **`35.809s (1,953.3)`** | **`73.488s (1,904.0)`** | **`155.616s (1,798.6)`** | **`74.45 tok/s`** |

    - `OPT-5 + Batch B` 단독 효과: `69.9K` `-0.165 s`, `139.9K` `-0.167 s` (`1,900 tok/s` 돌파), **`279.9K` `-0.610 s`** (`1,798.6 tok/s`, 기준 대비 누적 **`+49.8 tok/s / +2.85%`, `-4.0+ s`**), `280K` 웜 디코드 `56.1 ms/rnd` (`160t`, `49 rnd`, `57.82 tok/s`), `par4_160` `94.66 agg tok/s`.

---

### OPT-6: Engram 2-gram / 3-gram / 4-gram 헤드 인터리브 샤딩 (Wave 2 #1) — **`DONE` (`4ceb817d1`)**

- **구현 내역 (`4ceb817d1`)**:
  1. [engram.zig](../zig/src/families/dsv41/engram.zig), [engram_io.zig](../zig/src/families/dsv41/engram_io.zig), [engram_cache.zig](../zig/src/families/dsv41/engram_cache.zig), [prompt.zig](../zig/src/families/dsv41/prompt.zig), [round.zig](../zig/src/families/dsv41/round.zig), [model.zig](../zig/src/families/dsv41/model.zig): `TF_DS_ENGRAM_SHARD=contiguous|interleaved` 전 스택 구현 (`rankCols`, `rankRowSpans`, `hashesCols`, 다중 스팬 `"spans"` JSON 파서 및 `ScalePin.loadSpans`, `PlanParts` 핸드셰이크 및 `sf-disk` 네임스페이스 분리).
  2. 기동 시 `engram_wkv` `K=[1024..2048)` (`25.8 MiB`/레이어)만 RDMA 1회 인플레이스 스왑(`engramSwapInterleaved`, 체크포인트 무변경·VRAM 0 증가) → 양 랭크 **`4/4/4` (2/3/4-gram 각 4헤드)** 완전 대칭화.
  3. [extract_engram_rank.py](../tools/dsv41-hip/extract_engram_rank.py) `--interleave` 3-스팬 4K 정렬 추출 지원, [serve.conf](../tools/dsv41-hip/serve.conf) / [serve_lib.sh](../tools/dsv41-hip/serve_lib.sh) `ENGRAM_SHARD` 옵션 연동.
- **라이브 A/B 실측 결과 (`deploy 4ceb817d19a3`, `orig_model_fitq` 무쓰기 검증, `120W`)**:
  - **0-bit SHA 4/4 완전 일치**: `first_light` (`ed8503b17ca0`), `single_code_160` (`60a0718fbc4a`), `real_code_145k` 189,654t (`a87a2bae307f`), `synth_128k_cold` 139,940t (`565339bc4d33`) — 랭크 간 합산 분할점 변경에도 FP32 결합 후 BF16/토큰 출력 0-bit 동일!
  - **NVMe IOPS 완벽 대칭화**: `n1 / n0` IOPS 비율 **`1.00×`** (`real_code`: `1,484,726` vs `1,484,868`; `synth_128k`: `1,831,060` vs `1,831,135`).
  - **운용 결론 (기본값 유지)**: 현재 클러스터에서는 `node1` NVMe(`nvme1n1`, `2.60 ms/IO`)가 `node0` NVMe(`nvme0n1`, `4.26 ms/IO`)보다 **`1.67×` 빠르고** `engramReadAheadAll`이 46개 GPU 레이어 뒤에 I/O를 은폐하므로, TTFT는 `real_code_145k` `109.77s` vs `110.07s`, `synth_128k_cold` `74.21s` vs `74.22s`로 동일함. `node1` SSD에 `92.27 GiB` 재쓰기를 피하고 `contiguous`를 기본값으로 유지하며, 양 노드 NVMe가 대칭이거나 `node1`이 느린 환경에서는 `ENGRAM_SHARD=interleaved`로 즉시 활성화 가능.

---

### OPT-8: FITQ MoE 프리필 GEMM 심층 최적화 (Wave 2 #2) — **`DONE` (`d510b998b`)**

- **루프라인 & 단독 `.hsaco` 어블레이션 결과 (`rows=1024`, `top_k=6`, `e_local=384` TP=2, `d=5120`, `inter=1152`)**:
  - 순수 LPDDR5X 읽기 피크 실측(`1,620 MiB`): **`238.7 GB/s`** (`7.117 ms`).
  - `tf_ds_fitq_gateup_pre_t3` (`8.70~9.05 ms` ≈ `190~200 GB/s`) 및 `tf_ds_fitq_down_pre_t3` (`4.82~5.00 ms` ≈ `195 GB/s`)는 이미 물리 LPDDR5X 대역의 **85~95%를 포화**하고 있음.
  - 기존 `LoadTileT3` (`global_load_b64` + `4× ds_bpermute`)가 모든 대안(`v_alignbit_b32`/`lds_sync` asm `0.961×`, `Load4TilesB128` `0.908×`, `DirectB64` `0.863×`, `WideAllLT 26KiB` `1.000×/1.004×`, NT 가중치 `0.98×`)을 능가함을 실측으로 확정(회귀 후보 전량 폐기).
- **채택 및 적용 내역 (`d510b998b`)**:
  - [fitq_moe.hip](../zig/kernels/hip/dsv41/fitq_moe.hip) (`tf_ds_fitq_combine`): `top_k == 6` 6개 엑스퍼트 병렬 로드 언롤(MLP) + 프리필(`a.rows > 256`) 비임시(NT) 스트리밍 로드/스토어 적용(디코드 `a.rows <= 256`은 L2 캐시 경로 유지, `k=0..5` 동일 FMA 순서로 0-bit 보장) → 단독 **`0.657 → 0.644 ms` (`1.020×`, `228 GB/s`)**, `28 VGPR`, `0 spills`, `0 flat`.

---

### OPT-9: FITQ/FP8 Linear 프리필 GEMM 심층 최적화 (Wave 2 #3) — **`DONE` (`9b647dd18`)**

- **루프라인 진단 (`gfx1151`, `120W` PPT)**:
  - 순수 BF16 WMMA 피크 실측: **`52.39 TFLOP/s`**, 순수 INT8 WMMA 피크 실측: **`51.61 TOP/s`**.
  - `fp8_gemm_wmma_128_*`: 기존 E4M3fn 디코더(~278 insns/8원소) + 패딩 LDS(`36,864 B` → 1 WG/CU) + `512t` `2×2` 타일링(`1.0` LDS load/WMMA)으로 `23.7~30.4 TFLOP/s`에 머뭄.
  - `fitq_lin_pre_t4_128_*`: 32-bit `v_mul_lo_u32`(RDNA3 ¼-rate) 디코드가 `~9%`, 비파이프라이닝 GMEM이 `~6%`를 차지하며 `34~36 TOP/s`에 머뭄.
- **적용 내역 (`9b647dd18`, 0-bit 완전 동치, `0 spills`, `0 flat`)**:
  1. **[fp8.hip](../zig/kernels/hip/dsv41/fp8.hip) + [dense.zig](../zig/src/families/dsv41/dense.zig) + [registry.json](../zig/kernels/hip/dsv41/registry.json)**:
     - **FP16-trick 브랜치리스 E4M3fn→BF16 디코더 (`tf_ds_fp8_u2_to_bf16_u4`)**: 모든 254개 유한 E4M3fn 바이트(정규·비정규·`±0.0`)에 성립하는 항등식 `E4M3fn(b)·2^(sc-127) == FP16(((b&0x80)<<8)|((b&0x7F)<<7))·2^(sc-119)`를 `v_perm_b32` + `p + (p & 0x40004000u)` + `__half22float2`로 구현(`-fdenormal-fp-math=ieee` 전수 254×231 검증 **`errs=0`**). 프리필 GEMM(`128`/`64`)뿐 아니라 디코드 WMMA(`ks4`/`ks8`/`multi`/`shared_swiglu`)까지 동시 가속(`1.015×`).
     - **32-bank 무충돌 XOR LDS (`32,768 B` 정확) + `256t` `2×4` 웨이브(`4×2` 타일 = `0.75` LDS load/WMMA, `168 VGPR`, `2 WGs/CU`)**: `shared_w1w3` **`1.203×` (`36.6 TF`)**, `engram_wkv` **`1.121×` (`33.9 TF`)**, `shared_w2` **`1.127×` (`29.7 TF`)**, `wq_a` **`1.232×` (`37.1 TF`)**, `wkv` **`1.275×` (`30.2 TF`)**, `idx_wq_b` **`1.115×` (`31.6 TF`)**, `64×64` **`1.200×`** — **실모델 가중 평균 `+17.5%` (`-15.8 ms/1024t 청크`)**, 전 형태 **0-bit 동치**.
  2. **[fitq_linear.hip](../zig/kernels/hip/dsv41/fitq_linear.hip) + [fitq_linear.zig](../zig/src/families/dsv41/fitq_linear.zig) + [hip_load.zig](../zig/src/families/dsv41/hip_load.zig) + [registry.json](../zig/kernels/hip/dsv41/registry.json)**:
     - `FqlDecodeTileT4`에 `constexpr kFqlK0/K1` 및 무-시프트 `fv4` 마스크 적용(단, RDNA3 비-듀얼이슈 `v_alignbit_b32`는 실측 회귀 확인 후 제외).
     - 중형 프리필(`65..255`행)용 `pre_t4_128_*` K-청크 전역 로드 소프트웨어 파이프라이닝 (`91 VGPR`, `16 wv/SIMD`, `0 spills`).
     - 대형 프리필용 **`BM=256, BN=128, BK=64` (`fitq.lin.{pre_t4_256_f32, pre_t4_256_bf16, woa_pre_t4_256_bf16}`) 신규 추가** (`512t`, `4×2` 웨이브 = `0.75` `ds_load`/WMMA, 하프웨이브당 1타일만 디코드해 ¼-rate `v_mul_lo_u32` 디코드 및 가중치 대역 **2× 절감**, `112 VGPR`, `32,768 B` LDS, `0 spills`, INT32 결합법칙 0-bit 보장): `wo_a` **`1.101×` (`37.9 TOPS`)**, `wo_b` **`1.072×` (`37.4 TOPS`)**, `wq_b` **`1.018×` (`36.6 TOPS`)**, `2048`행 `1.055~1.074×` (`-7.8 ms/1024t 청크`).
- **Wave 2 라이브 E2E A/B 실측 (`run 20261220T070749Z`, `deploy 9b647dd186cf`, `kit 054bce8eb7f9`, `120W`, `L2_PREFETCH=1`)**:
  - **정합성**: `test` + `test-dsv41-hip-host` 통과, `lint` (`18` files, `0` issues), `isa-lint` (`105` functions, `0` issues), `run_gpu_tests.sh` 3/3 `exit 0` (`receipt 20261220T070518Z`), 수정 3개 `.hsaco` 전수 **`flat=0, scratch=0`**, 라이브 **0-bit SHA 4/4 일치** (`first_light` `ed8503b17ca0`, `single_code_160` `60a0718fbc4a`, `real_code_145k` `a87a2bae307f`, `synth_128k_cold` `565339bc4d33`), RDMA `rx_lost_frames Δ = 0 / 0`.
  - **누적 Wave 1 + Wave 2 E2E 콜드 프리필 & 디코드 진전 (`120W`, `wide --unbound`, `L2_PREFETCH=1`)**:

    | 단계 (커밋) | `~70K` 콜드 프리필 | `~140K` 콜드 프리필 | `189.7K` 실제 Zig 코드 | `~280K` 콜드 프리필 | `single_code_160` |
    |---|---|---|---|---|---|
    | 기준 (`5ecbb9c08`) | `1,934.3 tok/s` | `1,854.3 tok/s` | — | `1,748.8 tok/s` | — |
    | Wave 1 완료 (`91fc7c832`) | `35.809s (1,953.3)` | `73.488s (1,904.0)` | `109.77s (1,727.7)`* | `155.616s (1,798.6)` | `74.45 tok/s` |
    | **Wave 2 완료 (`9b647dd18`)** | **`35.628s (1,963.2)`** | **`72.570s (1,928.4)`** | **`107.769s (1,759.8)`** | **`153.012s (1,829.2)`** | **`75.39 tok/s`** |
    | **누적 개선 (vs 기준)** | **`+28.9 tok/s`** | **`+74.1 tok/s (+4.0%)`** | **`-2.00s (+1.9%)`** | **`+80.4 tok/s (+4.6%, -7.1s)`** | **`+0.94 tok/s` (`par4` `93.98`)** |

    \* `189.7K` 실제 Zig 코드 기준치는 `4ceb817d1` (Wave 1 커널 + OPT-6 contiguous) 동일 프롬프트 실측.

---

### OPT-10: `524K` 풀 컨텍스트 & 장시간 복합 스트레스 테스트 (Wave 2 #4) — **`DONE` (`run 20261220T070749Z`)**

- **실측 결과 (`deploy 9b647dd186cf`, `120W` 정숙, `wide --unbound` `524K / 2M pool / 4 streams`)**:
  1. **`509,661` 토큰 (`~510K`) 풀 컨텍스트 콜드 프리필**:
     - `HTTP 200 OK`, `cached=0`, **`ttft = 300.799 s` (`1,694.4 tok/s`)**, `sf-disk` `507,904t` (`248` 블록) 증분 저장 및 마감 `138 ms`.
     - 피크 시점 최소 실가용 RAM: **`node0 6.3 GiB` / `node1 5.7 GiB`** (기준 `6.5 / 5.8 GiB` 대비 변동 `≤0.2 GiB`, OOM 여유 충분).
  2. **`509,682` 토큰 (`~510K`) 웜 디코드 (`160` 토큰)**:
     - `HTTP 200 OK`, **`cached = 507,904` (`99.65%` KV 캐시 히트)**, `ttft = 2.052 s`, **`decode = 47.34 tok/s`** (`wall = 5.411 s`), 510K 전체 구간 레코드 ID(`rec29501_0`~`rec29501_344820`) 정확 요약 확인.
  3. **복합 스트레스 (장문 `139.9K` 콜드 프리필 + 짧은 요청 2회 인터럽트 새치기 + `40K` 강제 TCP 끊기 + 4세션 병렬 복구)**:
     - `cut_in_1` (`+3s` 투입): **`ttft = 1.446 s`** 즉시 응답 후 1000ms 교대 슬라이스로 `64t` 정상 완료 (`long_128k`는 총 `74.866s`에 정확 SHA `565339bc4d33`으로 완료).
     - `cancel_40k` (`1.51s` 후 소켓 강제 종료): 서버 오류/행 없이 즉시 정리, 직후 `cut_in_2` **`ttft = 1.786 s`** 정상 완료.
     - 직후 4세션 동시 디코드(`post_par4`, `640t`): 4/4 `HTTP 200 OK` (`73.07 agg tok/s`), 유휴 복귀 후 메모리 `node0 6.28 GiB / node1 5.66 GiB`(누수 0), 양 노드 온도 `57.6°C / 56.8°C`.
     - **전체 누적 `94,477` GPU-staged RDMA 컬렉티브 중 폴백 `0건`, 양 노드 전 인터페이스 `rx_lost_frames Δ = 0 / 0`**.

---

### OPT-7: 유지보수·관측성 정리 + 전수 버그/호스트/데드코드 정리 — **`DONE` (`91fc7c832`)**

1. **프록시/릴레이 TCP RST & HTTP 헤더 코드 통합**: [relay/protocol.py](../relay/protocol.py)에 `GracefulResetProtocol`, `open_upstream_connection`, `graceful_early_close`를 통합하여 [relay/relay_server.py](../relay/relay_server.py)와 [tools/dsv41-hip/strixfold_https_proxy.py](../tools/dsv41-hip/strixfold_https_proxy.py)의 중복 ~160줄을 제거하고, [relay/relay_helper.py](../relay/relay_helper.py)의 `_prompt` 중복도 제거 (`node0:~/tfp/bin/` 동기화 및 `relay/test_relay.py` 5/5 통과).
2. **`prefill_rate` 순수 연산 시간 보정**: [zig/src/core/lane_host.zig](../zig/src/core/lane_host.zig)에 `job.fill_ns`를 추가해 `fillStream` 활성 시간만 누적함으로써 새치기/디코드 교대 대기 시간을 `h.prefill_rate`에서 제외(벽시계 TTFT `job.began`은 유지, [lane_host_cut_test.zig](../zig/src/core/lane_host_cut_test.zig) 단위 테스트 추가). `run()` 루프의 이중 `lock/unlock`도 통합.
3. **경계 버그 수정 (`engram_cache.zig`)**: `EngramCache.prepare()`의 상한만 보던 검사를 `!t.hasRow(@intCast(x))`로 수정해 OPT-1 랭크 슬라이스 테이블(`row_base > 0`)에서 `row < row_base` 접근을 즉시 차단 + 단위 테스트 추가.
4. **호스트 핫패스 최적화**:
   - [engram_aio.zig](../zig/src/families/dsv41/engram_aio.zig): 링 인덱스 기반 슬롯 메타데이터 및 `io_submit` 스크래치 사전 할당 → AIO 배치당 힙 할당 5회 + 해제 5회 완전 제거 및 부분 할당 `errdefer` 안전성 확보.
   - [engram.zig](../zig/src/families/dsv41/engram.zig), [prompt.zig](../zig/src/families/dsv41/prompt.zig), [round.zig](../zig/src/families/dsv41/round.zig): `Hasher.hashesRange(lo, hi)` 추가 → 랭크별 64-bit `@mod` 나눗셈 및 `eh.hashes` 버퍼 50% 절감 (+ 0-bit 동치 단위 테스트).
   - [rdma_core.zig](../zig/src/families/dsv41/rdma_core.zig): `waitSend()`에서 `cq_send`를 먼저 폴링해 이미 완료된 TX 고속 경로의 vDSO `monotonicNs()` 호출 제거.
5. **데드 코드 일괄 정리 (순 `-36` LOC)**: 미존재 `_hc_fused`를 참조하던 `TF_HC_FUSE` / `tri_hc.fuse` / `fused()` / `Sink.cnt` / `hc_cnt` ([tri_hc.zig](../zig/src/families/dsv41/tri_hc.zig), [round.zig](../zig/src/families/dsv41/round.zig)), 미사용 `hcRotOn`, 중복 `decode_rows` 상수 ([tri_index.zig](../zig/src/families/dsv41/tri_index.zig), [tri_attn.zig](../zig/src/families/dsv41/tri_attn.zig), [tri_norm.zig](../zig/src/families/dsv41/tri_norm.zig)), 미사용 `TcpProxy.txSlot/rxSlot` ([tcp_proxy.zig](../zig/src/families/dsv41/tcp_proxy.zig)), 미사용 `Ops.to_bf16/toBf16` ([ops.zig](../zig/src/families/dsv41/ops.zig), [hip_load.zig](../zig/src/families/dsv41/hip_load.zig)), 도달 불가 Engram `if (pending)` 분기(`assert(pending == null)`로 대체) 제거.
