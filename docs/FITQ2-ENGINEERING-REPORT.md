# Pure FITQ 2.0 (`3.25 bpw`) 엔지니어링 · 최적화 · 정리 보고서 (`feat/dsv41-fitq2`)

> **작성일**: 2026-12-29 UTC  
> **브랜치 / 최종 커밋**: `feat/dsv41-fitq2` (`cd1d20ba1`)  
> **대상 하드웨어**: `2 × Beelink GTR9 Pro` (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 40 CU / 20 WGP, Wave32, 64 KiB LDS/CU, 32 MiB MALL, 128 GB LPDDR5X × 2, 80G USB4-over-RDMA, ROCm 10.1 / HIP 7.16, Linux 7.0 `kho=off`, Zig 0.17.0)  
> **사전 감사 문서**: [`FITQ2-AUDIT-AND-OPTIMIZATION.md`](FITQ2-AUDIT-AND-OPTIMIZATION.md) · [`FITQ2-OPTIMIZATION-ANALYSIS.md`](FITQ2-OPTIMIZATION-ANALYSIS.md)

---

## 1. 최종 아키텍처 달성 요약

Pure FITQ 2.0(`3.25 bpw`) 전환 및 Track 1 → Track 4-B+ 최적화 + 정리 패스(`cd1d20ba1`) 완료 기준 엔진 상태:

| 항목 | 최종 상태 (`cd1d20ba1`) | 비고 |
| --- | --- | --- |
| **네이티브 HIP 커널** | **202개 (13개 `.hsaco`)** | `0` VGPR spill, `0` scratch bytes, `0` `isa-lint`, `0` unreviewed `bit_cast` |
| **활성 Triton 런치** | **0회** | `AUX=hip` 기준 전 연산 네이티브 HIP 대체 (`OPT-F7`) |
| **활성 FP8 가중치 커널** | **0회 (`fp8.hip` 완전 제거)** | DSpark MTP 선형 34개/랭크 전부 FITQ 2.0 `fq4` 양자화 (`OPT-F6`) |
| **노드당 가중치 메모리** | **`108.09 GiB`** | `int8row` embed + Pure FITQ 2.0 `3.25 bpw` main + `fq2`/`fq4` MTP |
| **초기화 후 가용 RAM (`NonCmaAvail`)** | **`node0`: `5.9–6.0 GiB` · `node1`: `5.3 GiB`** | `524K ctx / 1M pool / 4 streams`, Vision `636 MiB`, Engram `384/512 MiB` row cache, 경고 `0`건 |
| **Unbound v2 사이드카** | **`568/568` 인플레이스 패치** | 추가 VRAM `0 MiB`, 경고 `0`건 |

---

## 2. 단계별 구현 및 커밋 이력

### Track 1–3: 핵심 커널·메모리·Prefill 최적화 (`be5125a0a`까지)
- **P0 실버그 수정**: `build_fitq2_cache.py` zero-copy `int8row` embed, `engram_cache.zig` `lc.sets == 0` OOB 가드, `abi.h` `static_assert` 보정, `llm.sh` FITQ 2.0 프로필 정리.
- **MoE & Linear 커널 최적화**:
  - `fitq2_moe.hip`: `gateup_pre` flat const-offset 12-wave/SIMD 구조, `down_pre_bf16` + `combine_bf16` (`MOE_PREFILL_BF16=1`, `cap=2048` 기준 노드당 `-125.8 MiB` 스크래치 절감), `rot_in_route` 퓨전, `combine_add` 누적 경로.
  - `fitq2_linear.hip`: Block-128 전 코드(`fq3p5`/`fq4`/`fq5`/`fq5p5`/`fq6`/`plain8`) decode/prefill (`BM=64/128/256`) + `pre256_fq6_f32` + `woaWobPreFused` + `sharedSwigluFused` / `sharedSwigluPreFused` + `head_plain8_m32_f32`.
- **DSpark MTP 라우티드 MoE FITQ 2.0 `fq2` 양자화 (`b00d05469`)**:
  - `tools/dsv41-hip/quantize_mtp_fitq2.py`로 `mtp.{0,1,2}.ffn.experts.{0..127}`을 lossless BF16에서 직접 FITQ 2.0 `fq2` (2.00 bpw)로 양자화 (`-1.97 GiB/노드`, 수용률 유지 + 8/8 `token_sha` 0-bit 일치).

### Track 4-A (`9228874e0`, `OPT-F7`): 잔여 Triton 런치 100% 네이티브 HIP 대체
- 잔여 활성 Triton 커널을 전부 네이티브 HIP로 교체하여 프로덕션 실행 시 **활성 Triton 런치 `0`회** 달성:
  - `aux_hc.hip`: `hc_finish_dec` / `hc_finish_dec_rot_q{1,2}` (병렬 Sinkhorn + 1-pass collapse + RMSNorm + Block-128 rot+A8 융합), `hc_sinkhorn`, `hc_post`, `hc_collapse`, `hc_tap`, `embed_init`, `tri_rmsnorm`.
  - `aux_gate.hip`: `route`, `rowmm2` (fp32 + indexer bf16 weights).
  - `aux_rope.hip`: `kv_norm_rope`, `rmsnorm_rope_fp4_store`, `rope_fp4qd_p2`.
  - `aux_markov.hip`: `markov_bias`, `markov_score`, `markov_finish`, `markov_pick`.
  - `aux_index.hip` / `aux_attn.hip`: `topk_sel`, `topk_finish`, `gather_tiles`, `score_keys`, `sparse_attn_merge`.

### Track 4-B (`05afe375a`, `OPT-F6`): DSpark MTP 선형 34개/랭크 FITQ 2.0 `fq4` 양자화
- `tools/dsv41-hip/quantize_mtp_fitq2.py build-linears`로 DSpark MTP 잔여 FP8 선형 전체(`mtp.{0,1,2}.attn.{wq_a,wkv,wq_b,wo_a[0..3],wo_b}`, `shared_experts.{w1,w3,w2}`, `mtp.0.main_proj`, 총 34개/랭크)를 Block-128 FITQ 2.0 `fq4`로 양자화:
  - 공유 `sign_in` 시드 설계: `mtp.{0,1,2}.attn.{wq_a,wkv}` 공용 시드 + `shared_experts.{w1,w3}`와 `experts.gate_up` 공용 시드.
  - 메인 랭크 캐시 리팩(`rank{0,1}of2-fitq2-325.bin`): `68`개 FP8 키 완전 제거, `204`개 FITQ 2.0 `fq4` 키 통합 (**노드당 `-169.47 MiB`**, `108.25 → 108.09 GiB`).
  - **활성 FP8 런치 `0`회** 달성.

### Track 4-B+ (`146ecefd7`): Par4 `R=20` 드래프터 퓨전 및 감사 버그 8건 일괄 수정
- **신규 커널 `tf_ds_fq2_woa_dec_fq4_rot_q_b128`** (`0` spill, `0` flat/scratch ops, `R={5,16,20}` 0-bit exact): MTP `wo_a(fq4)` → `wo_b(fq4)` 사이의 `dr.u` BF16 라운드트립과 `rot_q_b128` 런치를 제거.
- **실측 기반 커널별 행 임계값 최적화 (`R={16,20,24}`)**:
  - `canFusePairSmallBf16 <= 24`, `canFuseSharedSwiglu <= 32`, `canFuseWoaAttnParts` / `canFuseWoaWobDec <= 24`
  - 1-pass 프리필 커널이 2-pass 디코드 커널보다 유리한 `launchFq2` / `canFuseDecRope`는 `<= 16` 유지.
- **드래프터 이중 회전 제거 (`draft.zig`)**:
  - `dr.moe`: `decodeFq2Prep` → `sharedSwigluFusedWithIn`(`dr.q4_sc.act_*` 재사용) → `decodeFq2RunPrepped(accumulate=true)`.
  - `dr.mainKeys`: `main_norm` + 3-stage `wkv` 공용 입력을 단일 `rmsnormRot256` + `pairSmallBf16PreRotated` + `linearPreRotated`로 통합 (`absorb`당 `-2` 런치).
- **감사 버그 8건 수정**: `prompt.zig`(`hin_tap` 가드, `score_bytes` 추적, `all_shared_fq2`, `dspark` 스캔, `ch.fql` 가드), `model.zig`/`draft.zig`(`finishChunkTail`/`absorb` `dr.at` 클램프), `fitq_linear.zig`(`woaGroupMatch` 전체 검증), `round.zig`(`Graphs.run` `head_mode` 동기화 & 중복 `Probe.check` 제거), `aux.hip`(`TOPK_PAD_KEY` `-1LL` 처리).

### 정리 패스 (`cd1d20ba1`): 데드/중복 코드 & `fp8.hip` 완전 제거 (`-2,295`줄)
- **삭제 파일**:
  - `zig/kernels/hip/dsv41/fp8.hip` (`-1,074`줄, 11개 커널 제거 → 네이티브 `213 → 202`개)
  - `zig/src/families/dsv41/checkpoint.zig` (`-248`줄, `weights.Source.shards` 제거)
- **Zig 레거시/데드 경로 정리**: `dense.zig`, `fitq_experts.zig`, `weights.zig`, `model.zig`, `prompt.zig`, `draft.zig`, `round.zig`, `tri_norm.zig`(`_rowmm` 제거), `tri_hc.zig`(`_hc_finish_u` 제거), `fitq_linear.zig`(`sharedSwiglu*Opt` 통합), `hip_load.zig`(`glue.dspark_conf` 필수 바인딩 + `fq2_dec_small2_fq5`/`fq2_pre256_fq6_f32` 패킹 테스트 추가), `glue_test.zig`.
  - *(Engram NVMe FP8 테이블 지원 및 BF16 `dense.hip` 커널 5종은 그대로 유지)*
- **`aux_hc.hip` 중복 통합 (`-144`줄, 0-bit 동일)**:
  - 3중 복제된 Sinkhorn 루프 → `hc_sinkhorn_from_smix<TritonExact>` 단일 템플릿
  - `hc_finish_c` 3종 → `hc_finish_c_body<RotMode>`, `hc_finish_dec` 3종 → `hc_finish_dec_body<RotMode>`
  - `HcRotStage<(RotMode > 0), Waves>`로 plain 커널의 LDS 증가 `0 B` 유지 (`hc_finish_c` `148 B`, `hc_finish_dec` `180 B`, `flat_`/`scratch_` `0`건).

---

## 3. `rocprofv3` 및 2-노드 실측 진행 추이

프로덕션 사양(`2 × Beelink GTR9 Pro`, 80G USB4-over-RDMA, `524K ctx / 1M pool / 4 streams`, `GRAPHS=1`, `L2_PREFETCH=1`, `MOE_PREFILL_BF16=1`, `INDEX_APPROX=3`, `PREFILL_CHUNK=8192`, Vision ON):

| 단계 | 커밋 | 활성 Triton | 활성 FP8 | 9K Cold Prefill | 1S Decode (P1 / P2) | Par4 Decode (`384 tok`) | 노드당 Weights |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `opt3d` | `be5125a0a` | >0 | 7종 | `2,303.8 tok/s` | `70.8 tok/s` | `82.1 tok/s` | `108.25 GiB` |
| `opt4a3` | `9228874e0` | **0** | 7종 | `2,332.5 tok/s` | `74.2 / 75.5 tok/s` | `82.4 tok/s` (`4.663 s`) | `108.25 GiB` |
| `opt4b` | `05afe375a` | **0** | **0** | `2,332.8 tok/s` | `71.7 / 73.5 tok/s` | `80.5 tok/s` (`4.771 s`) | `108.09 GiB` |
| `opt4b2` | `146ecefd7` | **0** | **0** | **`2,318.7 tok/s`** | **`71.8 / 72.8 tok/s`** | **`83.3 tok/s` (`4.608 s`)** | **`108.09 GiB`** |

- **`rocprofv3` (`GRAPHS=0`, Par4 구간) `opt4b → opt4b2`**:
  - 전체 커널 런치: `66,809 → 62,448` (`-4,361` launches)
  - `shared_swiglu_rot_q_pre128_fq4`: `198× (35.24 ms) → 0×`
  - `woa_pre_fq4_bf16`: `78× (7.48 ms) → 0×` (`woa_dec_fq4_rot_q_b128`로 대체)
  - `rot_q_b128`: `1,461× → 720×` (`-50.7%`)
  - 6개 프롬프트 출력 SHA-256 **100% 일치**.

---

## 4. 최종 검증 요약 (`cd1d20ba1`)

- **호스트/CPU/키트 정적 검증**: `zig build test-dsv41-hip-host`, `zig build dsv41-cpu`, `zig build native-hip`, `tf-hip-kit verify` (`13` 네이티브 오브젝트 / `202` 네이티브 커널 + `202` AOT 슬롯, `0` VGPR spill, `0` scratch bytes, `0` `isa-lint`, `0` unreviewed `bit_cast`).
- **단일 GPU 테스트 (`run_gpu_tests.sh`)**: `tf-dsv41-hip-smoke` / `tf-dsv41-hip-abi-test` / `tf-dsv41-hip-glue-test` (`16/16 PASS`, `glue never launched: 0`).
- **2-노드 Unbound 실기 검증 (`deploy cd1d20ba1df5`, `node0-lan` + `node1`)**:
  - `568/568` Unbound override 적용 (`365` whole tensors + `5,568` sparse slices, `5.03 GiB`), `108.09 GiB` 로드, 경고/클램핑 `0`건.
  - 초기화 완료 후 `NonCmaAvail`: `rank0 = 6.04 GiB`, `rank1 = 5.30 GiB` (Vision `636 MiB` + Engram row cache `384/512 MiB` + `1M` KV pool 포함).
  - Probe(`0.271s`), 1S code, Cold `10,568` ptok Prefill, Par4 4스트림 동시 추론 전부 정상 통과 및 클린 종료 확인.
