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
| **OPT-4** | **P2** | `OPEN` | 간헐적 `>20 ms` 커널 아웃라이어 & 디코드 `>1 ms` RDMA 스파이크 원인 규명 | `256K` `>20ms` 6건(`444 ms`), `W1/W2` 디코드 `>1ms` RDMA `20~21건 (42~55 ms)` | 꼬리 지연(p99) 안정화 + 잠재 스톨 제거 | 낮음 (진단 먼저) |
| **OPT-5** | **P3** | `OPEN` | 잔존 Triton 소형 커널 네이티브 HIP 전환 (`_hc_partial`, `_engram_gate`, `_hc_post`, `_hc_finish_s`, `_bias`) | 전체 `1.4~1.9%` (`256K` 합계 `2.05 s`, 디코드 `~0.6 ms/rnd`) | 프리필 `-0.3~0.6 s @ 256K`, 디코드 `-0.2~0.3 ms/rnd` | 낮음~중간 (0-bit 동치) |
| **OPT-6** | **P3** | `OPEN` | Engram 2-gram / 3-gram 헤드 인터리브 샤딩 (근본 균형화) | `rank 0` 2-gram 8개 vs `rank 1` 3-gram 8개 구조적 편중 | OPT-1 후에도 편차 잔존 시 근본 해소 | 높음 (가중치/피어 로더 구조 변경) |
| **OPT-7** | **P3** | `OPEN` | 유지보수 정리: 프록시/릴레이 RST 보호 코드 중복 & `prefill_rate` 완료 메트릭 정밀화 | `strixfold_https_proxy.py` ↔ `relay_server.py` ~70줄 중복 | 코드 일관성·대시보드 정확도 개선 | 매우 낮음 |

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

### OPT-4: 간헐적 `>20 ms` 커널 아웃라이어 & 디코드 `>1 ms` RDMA 스파이크 원인 규명

- **현상 및 실측 근거**:
  - `W6 (256K)`: 평소 `1~6 ms`인 커널이 간헐적으로 `30~156 ms`로 급증한 건이 **6건 (합계 `443.9 ms`)**:
    - `t=67.06s` `aux_sparse_attn` `79.6 ms`, `t=67.63s` `fitq_down_pre` `71.8 ms`, `t=102.06s` `aux_index_rows` `30.2 ms`, `t=109.00s` `fitq_gateup_pre` `156.0 ms`, `t=109.68s` `aux_hc_mix_pf` `85.4 ms`, `t=144.22s` `coll_collect` `20.9 ms`
  - `W1/W2` 디코드: `coll_collect` 중앙값은 `40~55 µs`이나 `>1 ms` 스파이크가 `20~21건 (42~55 ms)` 발생 (`max 3.5~4.3 ms`).
- **검증할 가설**:
  1. `rocprofv3` 내부 트레이스 버퍼 플러시/디스크 기록 시점과 겹친 측정 아티팩트인지 (`rocprofv3` 없는 상태에서 호스트 라운드/청크 타이밍으로 재현 여부 대조).
  2. `120W` STAPM 전력 제한 / GPU 클럭 드롭 / KFD 선점 또는 USB4 RDMA `RTO`(8 ms) 재전송과 일치하는지 (`dmesg`, RDMA `counters`, `strixfold-thermald` 로그 대조).
- **완료 기준**: 실제 런타임 병목인지 프로파일러 아티팩트인지 명확히 판별하고, 런타임 원인일 경우 완화 패치 적용.

---

### OPT-5: 잔존 Triton 소형 커널 네이티브 HIP 전환 (`1.4~1.9%`)

- **현상 및 실측 근거** (`W6 256K` 프리필 / `W1·W2` 디코드):
  - 프리필 (`2.05 s`, `1.43%`): `_hc_partial` (`906.5 ms`, `0.63%`), `_engram_gate` (`542.9 ms`, `0.38%`), `_hc_post` (`358.5 ms`, `0.25%`), `_kv_norm_rope` (`80.5 ms`), `_topk_finish` (`68.1 ms`), `_embed_init` (`47.9 ms`).
  - 디코드 (`1.61~1.89%`): `_hc_finish_s` (`0.43~0.61%`), `_bias` (`0.52~0.55%`), `_topk_sel` (`0.20~0.29%`), `_kv_norm_rope` (`0.13~0.19%`).
- **방향**: OPT-1~OPT-4 완료 후 잔여 여유 최적화로 `_hc_partial` + `_hc_post` + `_engram_gate` 순으로 0-bit 네이티브 HIP 전환 검토.

---

### OPT-6: Engram 2-gram / 3-gram / 4-gram 헤드 인터리브 샤딩 (중기 아키텍처 검토)

- **배경**: OPT-1(4K 정렬 + 비대칭 행 캐시)로 `n1 / n0` I/O 대기 편차를 `2.04× → 1.34×`까지 줄였으나, 4-gram 8개가 모두 `rank 1`에 몰려 있어 고엔트로피 코드(`real_code_128k` `1,671 tok/s`) 및 느린 NVMe 환경에서는 구조적 편차가 남습니다. 각 랭크에 `2-gram 4개 + 3-gram 4개 + 4-gram 4개`를 균등 교차 배치하면 어떤 NVMe 조합에서도 미스율이 완전히 대칭화됩니다.
- **조건**: `engramPeerLoad` / 투영 가중치 열 순서 동기화가 필요해 변경 범위가 크므로, OPT-2~4 이후 별도 설계·착수.

---

### OPT-7: 유지보수·관측성 정리

1. [tools/dsv41-hip/strixfold_https_proxy.py](../tools/dsv41-hip/strixfold_https_proxy.py#L87-L155) ↔ [relay/relay_server.py](../relay/relay_server.py#L322-L390)의 `_GracefulResetProtocol` / `graceful_early_close` (~70줄 중복) 관리 전략 정리.
2. [zig/src/core/lane_host.zig](../zig/src/core/lane_host.zig#L642-L646): 새치기로 잠시 멈춘 긴 프롬프트 완료 시 `h.prefill_rate`가 대기 시간까지 포함해 순간 낮게 표시되는 부분을 순수 연산 시간 기준으로 보정할지 검토.
