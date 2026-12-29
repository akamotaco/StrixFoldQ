# Pure FITQ 2.0 코드베이스 전수 감사 및 추가 최적화 분석 (`feat/dsv41-fitq2`, `f812778bd` 기준)

> **구현 반영 현황 (`2026-12-29`, `cd1d20ba1`)**: 본 감사 스냅샷(`f812778bd`)에서 도출된 핵심 항목(P0 실버그, `OPT-F7` 잔여 Triton 100% HIP 대체, `OPT-F6` MTP 선형 `fq4` 양자화, Par4 `R=20` 드래프터 퓨전 및 감사 버그 8건 수정, `fp8.hip`·`checkpoint.zig` 데드코드 제거 및 `aux_hc.hip` 중복 통합)이 완료·검증되었습니다. 최종 구현 및 2-노드 실측 결과는 **[`FITQ2-ENGINEERING-REPORT.md`](FITQ2-ENGINEERING-REPORT.md)**를 참고하세요.

> **감사 기준**: 2026-12-29, 브랜치 `feat/dsv41-fitq2` (`HEAD f812778bd`), 타깃 `2 × Beelink GTR9 Pro (gfx1151, 40 CU / 20 WGP, Wave32, 64 KiB LDS/CU, 32 KiB L0 I$/WGP, 32 MiB MALL, 128 GiB LPDDR5X UMA × 2, 80G USB4-over-RDMA)`.
> - **실측 검증 대상**:
>   - 네이티브 HIP 소스 14개 + `abi.h` + `fitq_common.cuh` + `registry.json`
>   - 컴파일 산출물 `zig-out/native-hip/share/tensorfold/hip/gfx1151/dsv41/manifest.json` (`395` 커널: Native `193` + Triton AOT `202`) 및 `llvm-objdump` / `llvm-readelf` ISA 역어셈블리
>   - Zig 런타임/메모리/디스패치 (`zig/src/families/dsv41/*.zig`)
>   - 라이브 Pure FITQ 2.0 3.25bpw 랭크 캐시 `/home/ubuntu/models/tf-port/fitq2-325/rank1/rank-cache/rank1of2-fitq2-325.bin` (`108.25 GiB`, `3,802` 엔트리)
>   - 프로덕션 설정 `fitq2-325-final-8k-bench.conf` (`524K ctx / 1M pool / 4 streams / R=16 / 8K split-prefill / AUX=hip / HC_INLINE=1 / GRAPHS=1 / L2_PREFETCH=1 / DECODE_DIRECT=1 / MOE_PREFILL_BF16=1 / INDEX_APPROX=3`)
>   - Python/Shell FITQ 2.0 툴링 (`tools/dsv41-hip/*.py`, `*.sh`, `serve.conf`)
> - **현재 베이스라인 성능 (`deploy c53018006eff`)**: Cold Prefill `2,353~2,380 tok/s` (120W) / `2,456~2,504 tok/s` (140W), 1S Decode `62.64` (평균) / `86.69` (code) `tok/s` (`draft 5.05 ms/pass`), Par4 Decode `~90 tok/s` (`draft 8.00 ms/pass`), Weights `108.25 GiB/node`, 가용 `MemAvailable` `4.3 / 4.6 GiB`.

---

## 목차

1. [요약 보드 (실버그 · 중복 · 병목 · 추가 개선)](#1-요약-보드)
2. [즉시 수정이 필요한 실버그 (Live Bugs)](#2-즉시-수정이-필요한-실버그-live-bugs)
3. [라이브 FITQ 2.0 3.25bpw 텐서 분포 및 대역폭 베이스라인](#3-라이브-fitq-20-325bpw-텐서-분포-및-대역폭-베이스라인)
4. [중복 및 데드/레거시 코드 분석](#4-중복-및-데드레거시-코드-분석)
   - [4.1 HIP 커널 · `registry.json` · Triton AOT · `abi.h`](#41-hip-커널--registryjson--triton-aot--abih)
   - [4.2 Zig 런타임 · 디스패치 계층](#42-zig-런타임--디스패치-계층)
   - [4.3 Python · Shell 툴링 계층](#43-python--shell-툴링-계층)
5. [핵심 병목 분석 (ISA · 런타임 · 메모리 · 툴링)](#5-핵심-병목-분석)
   - [5.1 GPU 커널 마이크로아키텍처 병목 (ISA/HSACO 실측)](#51-gpu-커널-마이크로아키텍처-병목-isahsaco-실측)
   - [5.2 Zig 런타임 · 커널 런치 · DSpark MTP 드래프터 병목](#52-zig-런타임--커널-런치--dspark-mtp-드래프터-병목)
   - [5.3 VRAM · Coherent RDMA Slab · 호스트 메모리 분석](#53-vram--coherent-rdma-slab--호스트-메모리-분석)
   - [5.4 Python 툴링 성능 및 메모리 병목](#54-python-툴링-성능-및-메모리-병목)
6. [추가 개선 가능성 및 우선순위 로드맵](#6-추가-개선-가능성-및-우선순위-로드맵)

---

## 1. 요약 보드

| ID | 분류 | 우선순위 | 핵심 내용 | 기대 효과 (정량) | 정확도 영향 |
|---|---|---|---|---|---|
| **BUG-1** | 실버그 | **P0** | `build_fitq2_cache.py:532` `w.add_bytes()` 미존재 크래시 | 기본 경로 `AttributeError` 수정 + `2×631 MiB` RAM 복사 제거 | 0-bit exact |
| **BUG-2** | 실버그 | **P0** | `engram_cache.zig:708-714` `lc.sets == 0` 빈 슬라이스 OOB 프리페치 | `ENGRAM_ROW_CACHE_MIB=0` 시 패닉/UB 방지 | 0-bit exact |
| **BUG-3** | 실버그 | **P0** | `abi.h:319` 잘못된 `static_assert` (`pad0` 중복, `rot_pad0` 누락) | ABI 컴파일 타임 검증 정상화 | 0-bit exact |
| **BUG-4** | 실버그 | **P0** | `extract_fitq_vision.py` FITQ 1.0 전용 + `llm.sh` FITQ 1.0 기본값/오표시/플래그 순서 버그 | FITQ 2.0 단독 워크플로우 정합성 확보 | 해당 없음 |
| **OPT-F1** | MTP 병목 | **P0** | DSpark Par4 `R=20 > decode_rows(16)` 3중 폴백 해소 + `dr.mg` Direct RDMA + Greedy `markov_race(0)` + `rmsnormRot256` | **Par4 `draft_ms` 8.00 → ~6.3~6.8 ms (-15~20%)**, **1S 5.05 → ~4.5~4.7 ms**, Staged RDMA 3~5회/패스 제거 | **0-bit exact** |
| **OPT-F2** | GPU ISA | **P1** | `attn_merge_rope_rot_b128` flat→global, `hc_mix_dec` 16 KiB LDS 복구, `gate_logits`/`index_dec` 32 KiB XOR swizzle, `aux_rope` pow2 역수곱, `fitq2_linear` `epi_swz`, `ops.zig` 빈 WG 그리드 수정 | `hc_mix_dec`/`gate_logits`/`index_dec` 점유율 **+33%**, flat load `26→0`, 16-way LDS 뱅크 충돌 제거, 빈 WG `75~87.5%` 제거 | **0-bit exact** |
| **OPT-F3** | 메모리 | **P1** | `eph`에 Prompt Phase-B + Round + Drafter 임시 버퍼 에일리어싱 + `pidx` 축소 + `m.ix`/`idx_proj`/`nslot=2`/`m.aio`/rank1 `logits`/지연 `img_buf` | **+505~545 MiB/노드(524K) / +575~615 MiB/노드(1M)** 즉시 회수, 지연 `img_buf` 포함 **+825~935 MiB/노드** (`MemAvailable` 4.3 → **5.1~5.2+ GiB**) | **0-bit exact** |
| **OPT-F4** | 런타임 | **P1** | `fill8Async(ch.invalid)` 43회 제거 + `absorbMany` 동기화 분리 + Prefill L0/1/14 `.q2` 융합 + `bf16Scale` 융합 | 토큰 방출 레이턴시 **~0.4 ms 단축**, Prefill **-54 런치/청크** | **0-bit exact** |
| **OPT-F5** | MoE/Linear | **P2** | `gateup_pre` Ping-Pong 단일-디코더화(I$ 32.3→~16 KiB, 배리어 ½) + `Fq2WaveTotSc` 1회 사전계산 + `combine` VGPR 132→~64 + `head_plain8` NT 로드 | Prefill MoE L0 I$ 미스 및 배리어 50% 감소, `gateup_dec`/`down_dec` 중복 합산 72~160×→1×, MALL 보존 | **0-bit exact** |
| **OPT-F6** | MTP 선형 | **P2** | DSpark MTP FP8 선형(`330 MiB/노드`) FITQ 2.0 (`fq3/fq4`) 양자화 + MTP 전용 `fq2` MoE 고속 경로 | **-150~185 MiB/노드 VRAM**, 드래프터 선형 DRAM `264→115 MiB`, **1S `draft_ms` ~3.4~3.8 ms / Par4 ~5.3~5.8 ms** | 타깃 출력 **0-bit exact** (수용률만 검증) |
| **OPT-F7** | Triton 제거 | **P2** | Decode `hc_finish_c_rot_q{1,2}` 확장 + 잔여 활성 Triton 17개 HIP 대체 + Ratio-2 KV 7→1 융합 | Decode **-65~75 런치/라운드**, **~26 MiB DRAM/라운드 절감** (~1.0~1.6 ms/라운드) + **Triton AOT 202커널 의존성 완전 제거** | **0-bit exact** |
| **OPT-F8** | 중복/툴링 | **P2** | `fitq2_common.py` 추출, `fitq_common.cuh` 통합, `repack` 페이지캐시 방지, `llm.sh`/`serve_lib.sh` FITQ 1.0/1.5 정리 | Python/HIP/Shell 중복 대거 제거, 120 GiB repack 시 UMA 페이지캐시 오염 방지 | 해당 없음 |
| **OPT-F9** | 선택 옵션 | **P3** | BF16 TP AllGather (옵션), `m.rope_buf` on-the-fly/동적 사이징, Draft 전용 `fq4` LM Head, `-Dfitq2-codes=325bpw` 빌드 프로필 | RDMA Slab **-320 MiB** + 대역 2×, RoPE **-256~511 MiB**, 1S Draft **-0.75 ms**, `.hsaco` `1.22 MiB→~450 KiB` | BF16/sincosf: ~1 ULP; Draft head/프로필: 타깃 0-bit |

---

## 2. 즉시 수정이 필요한 실버그 (Live Bugs)

### BUG-1: `build_fitq2_cache.py` 기본 경로 `AttributeError` 크래시
- **위치**: [tools/dsv41-hip/build_fitq2_cache.py](../tools/dsv41-hip/build_fitq2_cache.py#L528-L535)
- **원인**: `write_embed_bf16(..., int8_embed=True)`(기본 CLI 설정)에서 `w.add_bytes("embed.weight.q|None", ...)` 및 `w.add_bytes("embed.weight.scales|None", ...)`를 호출하지만, `TfdsrkWriter`([L247-L346](../tools/dsv41-hip/build_fitq2_cache.py#L247-L346))는 `add()`만 정의하고 `add_bytes()`가 없습니다.
- **부수 문제**: `for w in writers.values():` 루프 안에서 `bytes(u8_view)`를 매 랭크마다 호출해 `631 MiB × 2`의 불필요한 메모리 복사도 유발합니다. `TfdsrkWriter.add()`는 이미 zero-copy `memoryview`를 받습니다([L272](../tools/dsv41-hip/build_fitq2_cache.py#L272)).
- **수정**: `w.add("embed.weight.q|None", "uint8", [V, D], u8_view)` / `w.add("embed.weight.scales|None", "float16", [V], sc_view)`로 교체.

### BUG-2: `EngramCache.finish()` `lc.sets == 0` 경로 빈 슬라이스 OOB
- **위치**: [zig/src/families/dsv41/engram_cache.zig](../zig/src/families/dsv41/engram_cache.zig#L707-L716)
- **원인**: `if (lc.sets > 0) { ... } else { ... }`의 `else` 분기(행 캐시 비활성화)에 `@prefetch(&lc.tags[pf_s * 2], ...)`와 `@prefetch(&lc.w_buf[pf_s * 2 * lc.row_w], ...)`가 복붙되어 남아 있습니다. `lc.sets == 0`일 때 `lc.tags`와 `lc.w_buf`는 빈 슬라이스(`&.{}`)이므로 `n_miss > 4`일 때 Debug/ReleaseSafe에서 즉시 OOB 패닉, ReleaseFast에서 UB가 발생합니다.
- **수정**: `else` 분기([L708-L713](../zig/src/families/dsv41/engram_cache.zig#L708-L713))의 프리페치 5줄 삭제.

### BUG-3: `abi.h` 잘못된 `static_assert`
- **위치**: [zig/kernels/hip/dsv41/abi.h](../zig/kernels/hip/dsv41/abi.h#L304-L319)
- **원인**: `tf_ds_aux_hc_finish_rot_args` 오프셋 검증 마지막 줄([L319](../zig/kernels/hip/dsv41/abi.h#L319))이 `offsetof(tf_ds_aux_hc_finish_rot_args, rot_pad0) == 164` 대신 이전 구조체의 `offsetof(tf_ds_aux_hc_finish_args, pad0) == 100`을 검증합니다.
- **수정**: `TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, rot_pad0) == 164, "rot_pad0");`로 교정 (또한 `tf_ds_fitq2_moe_args` [L646-L651](../zig/kernels/hip/dsv41/abi.h#L646-L651)도 36개 필드 중 6개만 검증 중이므로 보강 권장).

### BUG-4: `extract_fitq_vision.py` FITQ 2.0 비호환 및 `llm.sh` 설정 불일치
- **[extract_fitq_vision.py](../tools/dsv41-hip/extract_fitq_vision.py#L103-L108)**: 단일 `model.fitq` v1 헤더(`<4sIQ`, `magic == b"FITQ"`, `ver == 1`)만 읽어 Pure FITQ 2.0 샤드 safetensors(`fitq_manifest.json` v2)에서 동작하지 않으나, [serve.conf](../tools/dsv41-hip/serve.conf#L126-L127), [serve_lib.sh](../tools/dsv41-hip/serve_lib.sh#L161-L166), [deploy_rank0.sh](../tools/dsv41-hip/deploy_rank0.sh#L56), [native.zig](../zig/src/families/dsv41/native.zig#L369)에서 계속 안내/참조합니다.
- **[llm.sh](../tools/dsv41-hip/llm.sh)**:
  - Pure FITQ 2.0 바이너리는 커밋 `76840d2cd` 이후 FITQ 1.0/1.5 가중치를 거부([weights.zig](../zig/src/families/dsv41/weights.zig#L612-L621))하는데도, `cmd_start`([L1143, L1231](../tools/dsv41-hip/llm.sh#L1143))의 CLI 기본값이 여전히 `is_fitq2=0`(FITQ 1.0 `CONF_STOCK`)입니다.
  - [L1154-L1156](../tools/dsv41-hip/llm.sh#L1154-L1156): `--unbound --fitq2` 순서로 넘기면 `--fitq2`가 `is_unbound=0`으로 덮어씁니다.
  - [menu_status_summary](../tools/dsv41-hip/llm.sh#L1699-L1703): `fitq2` 분기가 빠져 실행 중인 FITQ 2.0 Stock/Unbound를 `"FITQ 1.0 Stock/Unbound"`로 오표시합니다.
  - [cmd_models_json](../tools/dsv41-hip/llm.sh#L698-L703) / [cmd_info](../tools/dsv41-hip/llm.sh#L563): `dsv41-fitq2-325` / `dsv41-fitq2-325-unbound` 매핑 누락.
  - [menu_start_deepseek](../tools/dsv41-hip/llm.sh#L1898-L1909): 커스텀 비전 메뉴에서 `fitq2*`의 VRAM 안전 기본값 `32k`가 `128k`로 덮어써짐.
- **[serve_lib.sh](../tools/dsv41-hip/serve_lib.sh#L173-L194)**: 삭제된 `tools/dsv41-hip/verify_inputs.sh`와 `build_fitq2_cache.py`가 생성하지 않는 `$BUNDLE/inputs_manifest.json` + `BUNDLE_SHA256`를 필수 요구합니다.

---

## 3. 라이브 FITQ 2.0 3.25bpw 텐서 분포 및 대역폭 베이스라인

`rank1of2-fitq2-325.bin` (`108.25 GiB`, `3,802` 엔트리) 헤더 및 디스크립터 실측 결과:

### 3.1 Main 모델 선형 프로젝션 실제 양자화 분포 (총 371개 FITQ 2.0 선형)

| 프로젝션 | 실제 포맷 (`meta_i32[0]`) | 레이어/슬라이스 수 | 크기 (MiB/노드) | 비고 |
|---|---|---:|---:|---|
| `attn.wq_a` | `plain8` (`7`) | 40 | 250.2 | `wkv`와 `sign_in` 40/40 상이 |
| `attn.wkv` | `plain8` (`7`) | 40 | 100.1 | |
| `attn.wq_b` | `fq5p5` (`5`): 32, `fq6` (`6`): 7, `plain8` (`7`): 1 | 40 | 598.8 | 항상 fused `*_bf16_rope` |
| `attn.wo_a.slice.{4..7}` | `plain8` (`7`) | 160 | 640.8 | `fq3p5`/`fq4` 0개 |
| `attn.wo_b` | `fq5p5` (`5`): 27, `plain8` (`7`): 13 | 40 | 665.8 | 항상 `*_f32` |
| `ffn.shared_experts.{w1,w3,w2}` | `fq4` (`3`) | 120 | 338.7 | `w1/w3.sign_in == experts.gu_sign_in` 40/40 |
| `attn.indexer.wq_b` | `plain8` (`7`) | 8 | ~40 | `wq_b`와 `sign_in` 8/8 상이 |
| `engram.wkv` | `plain8` (`7`) | 2 | 150.2 | |
| `head` (`lm_head`) | `plain8` (`7`, `rot_out=1`) | 1 | 315.9 | `fq4/fq5/fq6` 0개 |
| `embed.weight` | `int8row` | 1 | 631.2 | |
| `attn.compressor.wkv` / `idx_wk` | `bfloat16` (dense) | 소수 | <10 | `hipBLAS` 폴백 원인 (BF16-out GEMM 부재) |
| **`fq3p5` / `fq5` 전체 합계** | — | **0 / 0** | **0.0** | **3.25bpw에서 0% 사용** |

### 3.2 Routed MoE 실제 코드 분포 (`ffn.fitq2.desc`, 15,360개/방향 + MTP 384개/방향)

| 코드 ID | 이름 | Main Gate+Up (`66.77 GiB`) | Main Down (`35.01 GiB`) | MTP (`1.58 GiB`, 3L×128E) |
|---:|---|---:|---:|---:|
| `1..3` | `fq0p75`, `fq1`, `fq1p25` | `0` (0.0%) | `0` (0.0%) | `0` |
| `4` | `fq1p5` | `346` (2.3%) | `79` (0.5%) | `0` |
| `5` | `fq1p75` | `563` (3.7%) | `270` (1.8%) | `0` |
| `6` | `fq2` | `757` (4.9%) | `677` (4.4%) | **`384` (100.0%)** |
| `7` | `fq2p5` | `1,014` (6.6%) | `920` (6.0%) | `0` |
| `8` | `fq3` | `4,459` (29.0%) | `3,808` (24.8%) | `0` |
| `9` | `fq3p5` | `6,395` (41.6%) | `6,206` (40.4%) | `0` |
| `10` | `fq4` | `1,826` (11.9%) | `3,400` (22.1%) | `0` |

- Main MoE의 **82.5% (GU) / 87.3% (DN)**가 상위 3개 코드(`fq3`, `fq3p5`, `fq4`)에 집중되어 있으며, **MTP MoE는 100% 단일 코드 `fq2`**입니다.
- **DSpark MTP 전체 가중치 (`2,102.5 MiB/노드`)**: `ffn.fitq2` `1,620 MiB` + 비-MoE `471.2 MiB` (`main_proj` FP8 `77.34 MiB`, `markov_head.embed` BF16 `63.12 MiB`, `markov_head.head` FP16 `63.12 MiB`, `wq_b`/`wo_b` FP8 각 `61.88 MiB`, `shared.{w1,w2,w3}` FP8 `52.2 MiB`, `wo_a` FP8 `49.5 MiB`, `wq_a` FP8 `19.34 MiB`, `wkv` FP8 `7.73 MiB`, `hc_fn` FP32 `11.24 MiB`, `gate` FP16 `3.75 MiB`).
- **1-스텝 디코드 대역폭 하한 계산 (노드당)**:
  - 비-MoE 고정 읽기 (40L + Head): Attention `2,256 MiB` + Shared `339 MiB` + Gate `150 MiB` + HC_fn `150 MiB` + Head `316 MiB` = **`3.14 GiB`**.
  - `M=4` (1S MTP verify) Routed MoE: 평균 ~22.5 고유 전문가/레이어 ≈ **`6.10 GiB`** -> 합계 **`9.24 GiB`** (`220 GB/s` 실효 대역 기준 ~`42 ms` + Draft `5.05 ms` ≈ `47 ms` -> 실측 `62.6~86.7 tok/s`와 정확히 일치).

---

## 4. 중복 및 데드/레거시 코드 분석

### 4.1 HIP 커널 · `registry.json` · Triton AOT · `abi.h`

1. **`fitq2_linear.hip` (2,780줄, `1,217 KiB`, 84커널) 코드 중복 및 3.25bpw 미사용 비대화**:
   - **84개 핸들 중 52개가 Pure FITQ 2.0 3.25bpw에서 절대 호출되지 않음**: `fq3p5` 12개, `fq5` 8개, 비-공유 `fq4` 15개(`woa_*_fq4`, `head_fq4`, `*_fq4_bf16*`), 비-RoPE `fq5p5` 6개, `fq6` 미사용 4개, 비융합 `wo_a` plain8 4개, 소형 청크 전용 `pre_*` 3개.
   - `Fq2WideRaw`/`Fq2FetchWide`/`Fq2UnpackWide`([fitq2_linear.hip](../zig/kernels/hip/dsv41/fitq2_linear.hip#L1978-L2055))가 `Fq2RawTile`/`Fq2FetchRaw`/`Fq2UnpackTile`([L47-L230](../zig/kernels/hip/dsv41/fitq2_linear.hip#L47-L230))의 90% 중복(`kFq5` 외 5개 코드는 단순 필드 복사 후 위임; `kFq5` 내부 비트 추출도 복붙).
   - `Fq2DecBlock128Loop`([L634-L685](../zig/kernels/hip/dsv41/fitq2_linear.hip#L634-L685)) vs `Fq2DecSmallLoop`([L1645-L1695](../zig/kernels/hip/dsv41/fitq2_linear.hip#L1645-L1695)), `RotQOut`([L895-L916](../zig/kernels/hip/dsv41/fitq2_linear.hip#L895-L916)) vs `RotOutA8`([L2372-L2392](../zig/kernels/hip/dsv41/fitq2_linear.hip#L2372-L2392)), WHT128 output unrotate가 `fitq2_moe.hip` 포함 **5곳에 중복 구현**.
   - `tf_ds_fq2_pre_wide_body`([L2081-L2085](../zig/kernels/hip/dsv41/fitq2_linear.hip#L2081-L2085))에 미사용 `constexpr` 4개(`M_TILES`, `BK_TILES`, `BK_SHIFT`, `B_XOR_SHIFT`) 잔존.
2. **`aux_hc.hip` 100줄 중복**:
   - `tf_ds_aux_hc_finish_c_d5120`([aux_hc.hip](../zig/kernels/hip/dsv41/aux_hc.hip#L330-L427))와 `hc_finish_c_rot_body`([L430-L563](../zig/kernels/hip/dsv41/aux_hc.hip#L430-L563))의 RMS 합산·`s_mix` 리덕션·Sinkhorn·pre/post/comb 출력부가 문자 수준 동일 -> `template <int RotMode>` 1개로 통합 가능.
3. **`fp8.hip` 레거시 및 주석/구현 불일치**:
   - Main 모델에는 FP8 텐서가 0개이고 MTP도 `fq2` MoE로 전환되어, `fp8.gemm_wmma_{64,128}_f32`와 `fp8.moe_q4_{gateup,down}`(Q4 MTP 전용)은 3.25bpw 기본 경로에서 미사용입니다.
   - [fp8.hip](../zig/kernels/hip/dsv41/fp8.hip#L386) 주석은 `128x128 uses BK=32 (16,384 B)`라고 적혀 있으나 실제 인스턴스화([L588](../zig/kernels/hip/dsv41/fp8.hip#L588))는 `BK=64` (`32,768 B`)이며, [L543](../zig/kernels/hip/dsv41/fp8.hip#L543)은 `k_tiles * 64`를 하드코딩합니다.
4. **디바이스 헬퍼 파일 간 광범위 중복**:
   - `aux_gate.hip`, `aux.hip`, `glue.hip`, `coll.hip` 4개 파일이 [fitq_common.cuh](../zig/kernels/hip/dsv41/fitq_common.cuh)를 include하지 않음.
   - `gp<T>()` 6개 파일 중복, `bf16x16`/`f32x8` 7개 파일 중복, `wave_red_dpp_triton` 완전 동일 복제([aux_gate.hip](../zig/kernels/hip/dsv41/aux_gate.hip#L308-L315) == [aux_rope.hip](../zig/kernels/hip/dsv41/aux_rope.hip#L108-L115)), **Block-128 WHT+A8 양자화를 [aux_attn.hip](../zig/kernels/hip/dsv41/aux_attn.hip#L422-L463)에 수동 인라인**(`fitq_common.cuh` 이미 include!), WMMA 프래그먼트 로더 5개 파일 중복, Float-to-sortable-key 3개 파일 중복, **Bitonic sort 4중 구현**(그중 3개는 느린 45~66배리어 LDS 전용: [aux.hip](../zig/kernels/hip/dsv41/aux.hip#L977-L993), [aux_index.hip](../zig/kernels/hip/dsv41/aux_index.hip#L1073-L1086), [glue.hip](../zig/kernels/hip/dsv41/glue.hip#L546-L573)), [aux_index.hip](../zig/kernels/hip/dsv41/aux_index.hip#L485-L619) 135줄 복붙, [aux.hip](../zig/kernels/hip/dsv41/aux.hip#L231-L883) radix fallback 4회 중복.
5. **Triton AOT 킷 / `registry.json` / `abi.h` 잉여**:
   - `manifest.json` 총 395커널 중 **202개가 Triton AOT**이며, 기본 `TF_DS_AUX=hip`에서 `required.dsv41`의 Triton 36개 중 **19개가 100% Native HIP에 의해 가려짐** (`launches.json` 59.8%, `derived_launches.json` 67.1%가 미사용 케이스; EXL3 잔재 4종 `_gemm`, `_q_kv_norm`, `_rmsnorm_rot`, `_sparse_attn_merge_rot2`도 `launches.json`에 잔존).
   - [registry.json](../zig/kernels/hip/dsv41/registry.json#L13-L22): `required.dsv41`에 native 6개(`aux.sparse_attn`, `aux.index_rows`, `aux.hc_mix_pf_c`, `aux.hc_finish_c`, `coll.stage`, `coll.collect`) 중복 선언; `fitq2_linear.hip` owner가 구 `"fitq15-tp2"`로 잔존.
   - [abi.h](../zig/kernels/hip/dsv41/abi.h): `tf_ds_aux_hc_finish_args`의 `x, pre_in, flags` (`24 B`, `rot_args` 포함) 완전 미사용, `tf_ds_aux_attn_args` `16 B`, `rot1024_args` `8 B`, `gate_args`/`kv_norm_rope_args`/`rope_fp4qd_p2_args`/`markov_bias_args`의 미사용 필드 및 FITQ 1.5 명칭(`rot1024`) 잔존.
   - Vision: 기본 W8A8 모드에서 `vision.linear_wmma`, `vision.linear_add_wmma`, `vision.attention_wmma`, `vision.attention`, `vision.rope`, `vision.add`, `vision.silu_mul` 7개는 폴백 전용(`TF_DS_VISION_BF16=1`).

### 4.2 Zig 런타임 · 디스패치 계층

- **항상 `0`인 송신 버퍼 필드**: [prompt.zig](../zig/src/families/dsv41/prompt.zig#L145)의 `Engine.sendOf()`가 첫 인자를 무시하고 항상 `recv + rank*bytes`를 반환해 `rd.{pa,pm,ek,hl,head_meta_send}`([round.zig](../zig/src/families/dsv41/round.zig#L210-L217)), `dr.{pa,pm}`([draft.zig](../zig/src/families/dsv41/draft.zig#L322-L337)), `ch.{pa,pm,head_l}`([prompt.zig](../zig/src/families/dsv41/prompt.zig#L437-L438))가 영구적으로 `0`.
- **미호출/레거시 함수**:
  - [fitq_linear.zig](../zig/src/families/dsv41/fitq_linear.zig#L1092) `sharedSwigluFusedOpt`, [L1310](../zig/src/families/dsv41/fitq_linear.zig#L1310) `sharedSwigluPreFusedOpt` (0 callers).
  - [lanes.zig](../zig/src/families/dsv41/lanes.zig#L2320) `followImages` (단위 테스트 전용; 프로덕션은 `followImagesStream`).
  - [tri_hc.zig](../zig/src/families/dsv41/tri_hc.zig#L40) `hcPf2Ok`, [L248](../zig/src/families/dsv41/tri_hc.zig#L248) `hcPrePf`, [L159](../zig/src/families/dsv41/tri_hc.zig#L159) 미등록 `_hc_finish_u`; [tri_norm.zig](../zig/src/families/dsv41/tri_norm.zig#L115) 미등록 `_rowmm`.
  - [engram.zig](../zig/src/families/dsv41/engram.zig#L301-L376) FP8 E4M3 `decodeRow`/`decodeRows` 및 `hashesCols`/`hashesRange`/`hashes`([L264-L290](../zig/src/families/dsv41/engram.zig#L264-L290)); [engram_cache.zig](../zig/src/families/dsv41/engram_cache.zig#L454) `missSAlways`.
  - [coll.zig](../zig/src/families/dsv41/coll.zig#L75-L114): 4노드 2D TP4 `exchange` (미구현, `model.zig:222`가 `world != 2` 거부) 및 CUDA 잔재 `Phase.ring_setup`.
  - [weights.zig](../zig/src/families/dsv41/weights.zig#L697) `lay.idx_proj` (`5.0 MiB` VRAM, `AUX=hip`에서 100% 미사용), `lay.q4_experts` (`fq2` MTP 기본화 이후 레거시 폴백).
- **디스패치 중복**: [fitq_linear.zig](../zig/src/families/dsv41/fitq_linear.zig#L650-L814)와 [L1366-L1482](../zig/src/families/dsv41/fitq_linear.zig#L1366-L1482)의 `wo_a` 4-슬라이스 마샬링·`buf_u` 레이아웃 계산 3중 중복; [round.zig](../zig/src/families/dsv41/round.zig#L645-L714)/[prompt.zig](../zig/src/families/dsv41/prompt.zig#L1203-L1231)/[draft.zig](../zig/src/families/dsv41/draft.zig#L670-L754)의 선형/어텐션 분기 중복; 256B 정렬 헬퍼 3중 선언.

### 4.3 Python · Shell 툴링 계층

- **Python 3중 구현 매트릭스**:

| 중복 모듈 | `build_fitq2_cache.py` | `build_fitq2_unbound_sidecar.py` | `quantize_mtp_fitq2.py` | 드리프트/위험 |
|---|---|---|---|---|
| 코드 테이블 (`MOE`/`LINEAR`/`DTYPE`) | `L42-L64, L258` | `L39-L65` (역방향) | `L41-L58` | 단일 진실원 부재 |
| `TfdsrkReader` / `TfdsrkWriter` | `L224-L346` (16 MiB 버퍼, tuple 반환) | `L68-L137` (**8 KiB 버퍼**, int 반환, UTF-8) | `L61-L123` (16 MiB, compact ASCII) | 3개 모두 atomic `.tmp`+`os.replace` 부재 |
| `pack_states_om` / `plain8` 타일링 | `L373-L376` | `L282-L289, L384-L387` | `L158-L164` | `unbound`의 `shared.w2`에 `plain8` 처리 누락, `mtp` self-test에 `is_split` 누락 |
| 40B `ExpertDesc` + TP2 샤딩 | `L563-L699` | `L192-L202, L527-L583` | `L330-L413` | `unbound`에서 rank0/rank1 `ol0==ol1` 미검증 |
| `gate_bias_vl.safetensors` 출력 | `L702-L722` (40L, 8B 패딩 누락, 조용히 실패) | — | (`extract_fitq_vision.py:204-237`: 43L, 8B 패딩, finite 검증) | SHA-256 불일치 + 허위 성공 로그 |

- **Shell 툴링 중복 및 레거시**:
  - [llm.sh](../tools/dsv41-hip/llm.sh) (2,159줄): Pure FITQ 2.0에서 실행 불가한 FITQ 1.0/1.5 프로필/메뉴/변수, 외부 WarpGrid/Mistral 5 오케스트레이션 ~420줄(개인 경로·`enp198s0` 하드코딩), Thunderbolt 속도 스캔 3중 중복([usb4_lib.sh](../tools/dsv41-hip/usb4_lib.sh)와 중복), Non-CMA 메모리 계산 6중 중복, `serve_lib.sh`와 플래그 범위 검증 중복.
  - [serve.conf](../tools/dsv41-hip/serve.conf#L70) / [preflight.sh](../tools/dsv41-hip/preflight.sh#L456-L457) / [pi_models.template.json](../tools/dsv41-hip/pi_models.template.json#L4-L10) / `tools/dsv41-hip/__pycache__/{merge_fitq15_unbound,package_fitq15_hf}.cpython-314.pyc`: 구 `fitq-1214` 경로, 삭제된 `verify_inputs.sh`, 구 `ds4|ds4-server` 프로세스명, 누락된 `TF_DS_L2_PREFETCH_MIB` 옵션.

---

## 5. 핵심 병목 분석

### 5.1 GPU 커널 마이크로아키텍처 병목 (ISA/HSACO 실측)

1. **`fitq2.lin.attn_merge_rope_rot_b128` — 전체 193개 네이티브 커널 중 유일한 `flat_load`/`flat_store` 발생** ([fitq2_linear.hip](../zig/kernels/hip/dsv41/fitq2_linear.hip#L422-L433))
   - `llvm-objdump` 실측: `flat_load = 14`, `flat_store = 12`, **`global_load/store = 0`**, `insns = 2,168`.
   - 원인: by-value struct `tf_ds_fitq_attn_rot1024_args`의 `uint64_t` 필드를 `tf_ds_gconst`/`tf_ds_gmut`(`address_space(1)`) 대신 generic 포인터로 캐스팅해 LLVM 주소공간 추론 실패.
   - 수정: 11개 포인터 캐스트를 `tf_ds_gconst`/`tf_ds_gmut`로 변경 -> `flat_*` 0개 (0-bit exact).

2. **LDS 점유율 절벽 3곳 (단 몇 백~수 KiB 초과로 점유율 `-25%`)**:
   - **`aux.hc_mix_dec`** ([aux_hc.hip](../zig/kernels/hip/dsv41/aux_hc.hip#L225-L226)): 실측 **`lds = 16,704 B`** (`16 KiB + 320 B`). `s_cp[16][5]` 320 B가 `16,384 B` 경계를 넘어 **4 WGs/CU → 3 WGs/CU (-25% 점유율)**. `s_cp`를 L1/K$ 직접 읽기나 레지스터화하면 즉시 **+33% 점유율** 회복.
   - **`aux.gate_logits`** ([aux_gate.hip](../zig/kernels/hip/dsv41/aux_gate.hip#L63-L65)): `163 VGPR, 40,960 B LDS` (`PITCH = BK+8 = 40` 패딩). VGPR상 4 WGs/WGP 가능하나 LDS가 32 KiB를 넘어 **3 WGs/WGP (-25%)**. XOR swizzle (`PITCH=32`) -> `32,768 B` 정확 일치, **+33% 점유율**.
   - **`aux.index_dec`** ([aux_index.hip](../zig/kernels/hip/dsv41/aux_index.hip#L636)): `157 VGPR, 35,360 B LDS` (`KPAD = ID+8`). 역시 32 KiB 절벽으로 4 → 3 WGs/WGP 제한. 추가로 내부 루프([L671-L760](../zig/kernels/hip/dsv41/aux_index.hip#L671-L760))에서 2의 거듭제곱 `cb=8`에 **6회 소프트웨어 나눗셈(`v_rcp_f32`)** 수행 (`cb_sh = __ffs(cb)-1`로 제거 가능) + 타일당 배리어 2회(`s_tmax[2][4]` 더블버퍼링으로 1회로 감소).

3. **L0 I-Cache (`32 KiB/WGP`) 초과 대형 커널 및 과다 배리어**:
   - `llvm-readelf` 실측 코드 크기:
     - `tf_ds_aux_topk_pruned_f32`: **`67.0 KiB`**
     - `tf_ds_fq2_woa_pre256_fq4_rot_q_b128`: **`42.8 KiB`**
     - `tf_ds_fq2_shared_swiglu_rot_q_pre128_fq4`: **`40.5 KiB`**
     - `tf_ds_fq2_moe_gateup_pre`: **`32.3 KiB`** (`5,674` insns, Block-128당 `__syncthreads()` **8회 = 타일당 320회 배리어!**)
     - `tf_ds_aux_hc_mix_pf_c_d5120`: **`28.8 KiB`** (`for (h=0..7)` 풀 언롤)
   - 특히 **`fitq2.moe.gateup_pre`**([fitq2_moe.hip](../zig/kernels/hip/dsv41/fitq2_moe.hip#L1158-L1200))는 10-code `Fq2MoeDecodeFromRaw`를 Stage 0~3에 **4번 인라인**해 코드가 32.3 KiB로 팽창했고, 단일버퍼 `sh.k.a`로 배리어가 2배입니다. Stage 2에서 `down_pre`(15 KiB, ping-pong `tf_ds_lds_sync`)에 적용한 구조로 통합하면 I$ 미스와 배리어를 동시에 절반으로 줄일 수 있습니다. 또한 현재 `2wm×8wn`은 `WMMA/LDS = 0.67`이며 `b`를 Gate/Up에서 2회 읽습니다.

4. **`fitq2_linear.hip` 에필로그 8-way ~ 16-way LDS 뱅크 충돌**:
   - `tf_ds_fq2_pre_wide_body`([L2356-L2363](../zig/kernels/hip/dsv41/fitq2_linear.hip#L2356-L2363)), `pre_body`([L1165](../zig/kernels/hip/dsv41/fitq2_linear.hip#L1165)), `shared_swiglu_rot_q_pre128_fq4`([L2730](../zig/kernels/hip/dsv41/fitq2_linear.hip#L2730)), `dec_body` WMMA 경로([L951, L963](../zig/kernels/hip/dsv41/fitq2_linear.hip#L951-L963)), `head_plain8_m32_f32`([L1585](../zig/kernels/hip/dsv41/fitq2_linear.hip#L1585)), `dec_small2_body` WMMA 경로([L1798](../zig/kernels/hip/dsv41/fitq2_linear.hip#L1798))에서 행 스트라이드가 `32/64/128 float` (`0 mod 128 B`)인데 `sub_lane`이 행을, 상수가 열을 인덱싱해 **8-way~16-way LDS 뱅크 충돌**이 발생합니다.
   - `Fq2UnrotateStore`([L511](../zig/kernels/hip/dsv41/fitq2_linear.hip#L511))에 이미 `epi_swz` 파라미터가 준비되어 있으나 모든 호출부가 `0`으로 넘기고 있습니다. `fitq2_moe.hip`([L790](../zig/kernels/hip/dsv41/fitq2_moe.hip#L790))처럼 `(sub_lane & 7) << 2`를 적용하면 추가 LDS 0 B로 뱅크 충돌이 해소됩니다.

5. **`fitq2_moe.hip` 디코드 중복 계산 및 VGPR 과다**:
   - **`Fq2WaveTotSc` 72~160회 중복 계산**([fitq2_moe.hip](../zig/kernels/hip/dsv41/fitq2_moe.hip#L932), [L996](../zig/kernels/hip/dsv41/fitq2_moe.hip#L996)): `gateup_dec`의 `ks==0` (9블록 × 4웨이브 × 2패스 = 72회/그룹), `down_dec` (40블록 × 4웨이브 = 160회/그룹)에서 토큰당 불변 스칼라 `sum_b(act_sc * act_sm)`을 매번 재계산합니다. `rot_in` 단계에서 토큰당 1개 `float`로 사전계산하거나 1회만 계산하도록 개선 가능.
   - **`combine` / `combine_add` VGPR = 132**([L471-L485](../zig/kernels/hip/dsv41/fitq2_moe.hip#L471-L485)): `v[6]` 24개 float 동시 레지스터 적재 + `NT` 양쪽 분기 인라인으로 단순 합산 커널이 132 VGPR(`combine_bf16`은 62 VGPR).
   - **MTP `fq2` MoE의 10-way 동적 분기 오버헤드**: 384/384 전문가가 100% `fq2`인데도 일반 `gateup_dec`(`47 ds_bpermute + 54 v_alignbit`) / `down_dec`(`37 ds_bpermute + 54 v_alignbit`)을 통과합니다. 컴파일 타임 `<kMoeFq2>` 특화 커널은 `MakeFq2Plan` 0, 조건분기 0, 무조건 `tile[r]` 1-로드로 단축됩니다.
   - `rot_in_route_b128`([L849](../zig/kernels/hip/dsv41/fitq2_moe.hip#L849)): 512스레드(16웨이브)로 런칭해 놓고 `if (tid >= 256) return;`으로 8웨이브를 버립니다(`b += 16u`로 16웨이브 전부 활용 가능).

6. **보조/어텐션/비전/글루 커널 병목**:
   - **`aux.sparse_attn` / `_rot_b128`**([aux_attn.hip](../zig/kernels/hip/dsv41/aux_attn.hip#L382-L475)): 에필로그 64회 IEEE 나눗셈(`128~144 v_div_scale` + `67~75 v_rcp_f32`), 수동 인라인 WHT로 인한 `40 ds_bpermute`, `s_o[32][516]` 16-bit 뱅크 충돌 `64 ds_store_b16`, `kc→kt` 스칼라 `32 ds_load_u16`.
   - **`aux_rope.hip`**([aux_rope.hip](../zig/kernels/hip/dsv41/aux_rope.hip#L195-L207), [L404-L405](../zig/kernels/hip/dsv41/aux_rope.hip#L404-L405)): 정확한 2의 거듭제곱 `pow2_ceil`에 `__fdiv_rn`을 써서 **20 `v_div_scale` + 11 `v_rcp_f32`** 발생 -> `__uint_as_float((254u << 23) - __float_as_uint(sb))` 곱셈 치환 시 **0-bit 완전 동일**.
   - **`ops.zig` + `glue.hip` 빈 워크그룹 버그**([ops.zig](../zig/src/families/dsv41/ops.zig#L43-L65)): `toF32`/`f16ToF32`는 스레드당 8원소인데 `blocks(count, 256)`으로 런칭(**87.5% 빈 WG**), `add2Bf16`은 스레드당 4원소인데 `blocks(count, 256)` 런칭(**75% 빈 WG**).
   - **`aux.markov_race`**([aux_markov.hip](../zig/kernels/hip/dsv41/aux_markov.hip#L63-L122)): `grid=(n_rows, 1, 1)`이라 디코드 `N=1..4`에서 **40 CU 중 1~4 CU만 활성(90~97.5% 유휴)**한 채 행당 `129,280`회 `logf`/`log1pf`를 스칼라 로드로 수행.
   - **`vision.hip`**([vision.hip](../zig/kernels/hip/dsv41/vision.hip#L84-L129), [L975-L1007](../zig/kernels/hip/dsv41/vision.hip#L975-L1007)): 기본 W8A8 모드에서도 `patch_embed` (`K=588`, `% 32 != 0`)가 느린 스칼라 `vision.linear`로 폴백; `quant_rht128_row`가 Aligner 입력을 **DRAM 2회 읽기 + WHT128 2회 실행**; `unfold` 비연속 18 B 스트라이드 저장.
   - **`head_plain8` MALL 스래싱**: 매 스텝 마지막에 `316 MiB` (`32 MiB` MALL의 10×)를 일반 캐시 로드로 읽어 `L2_PREFETCH`된 L0/드래프터 캐시를 전부 밀어냄 -> NT 로드 A/B 검증 가치가 큼.
   - **`fitq2.lin.pre128_*` 점유율 힌트 과도 제약**: LDS가 `32,768 B`라 물리 최대가 `2 WGs/CU = 8 waves/SIMD`인데 `amdgpu_waves_per_eu(12, 16)`으로 LLVM을 128 VGPR 이하로 불필요하게 조임.

---

### 5.2 Zig 런타임 · 커널 런치 · DSpark MTP 드래프터 병목

#### A. 프로덕션 커널 런치 실측 카운트

| 워크로드 | 메인 스트림 런치 수 | RDMA 동기화 | 잔존 Triton 런치 | 주요 비효율 |
|---|---:|---:|---:|---|
| **Decode (`R=1..16`, 40L, `>16K`)** | **1,118** (+120 `l2_prefetch` = **1,238**) | **83** (전부 Direct) | **103** (`80× _hc_finish_s`, `8× _rowmm2`, `4× _rmsnorm`, `4× _topk_sel`, `3× _hc_post`, `3× _tap`, `1× _collapse_norm`) | `40× rot_q2_b128` 미융합, Ratio-2 KV 7커널×3L=21런치, 3× 무의미한 `fill8Async(ch.invalid)`, 3-stretch 그래프 단절(`engramLand` CPU 디코드) |
| **Prefill (`8K` = 2×4096 half)** | ~30/L + Indexer/Engram | 2/L + Engram | 소수 (`_hc_post`, `_collapse_norm`, `_rowmm2`) | 40× 무의미한 `fill8Async(ch.invalid)`, L0/1/14 `.q2` 누락(+6런치), Indexer `bf16Scale` 미융합(+8런치), `hipBLAS` 폴백 5회 |
| **DSpark `absorbMany`** | 7 (1S) / 10 (Par4), **비그래프 Eager** | 0 | 1 (`_rmsnorm`) | `model.zig:1820` `stream.synchronize()`로 토큰 방출 **~0.45 ms 직접 블로킹**, `N=1` 불필요 `copyRows` |
| **DSpark `pass` (1S `R=5, steps=5`)** | **99 (sampled) / 104 (greedy)** | **11 (6 Direct + 5 Staged!)** | **24~28** | `dr.mg` 512 B Staged RDMA 5회, Greedy Triton 2커널×5, FP8 무융합 선형, `w.head` `316 MiB`(1.52 ms = 30%), `rmsnorm`+`rot_q` 미융합 |
| **DSpark `pass` (Par4 `R=20, steps=3`)** | **89 (sampled) / 92 (greedy)** | **9 (6 Direct + 3 Staged!)** | **24~28 (+6 `_hc_mix_part`!)** | **`R=20 > 16` 3중 폴백**: `_hc_mix_part` Triton 6회, `sparse_attn` 20 WGs (50% 유휴), `gate_logits` **2 WGs (95% 유휴!)** |

#### B. DSpark 드래프터 시간 분해 (`5.05 ms` 1S / `8.00 ms` Par4)
1. **Par4 `R=20 > tri.decode_rows (16)` 3중 폴백** ([tri_hc.zig](../zig/src/families/dsv41/tri_hc.zig#L95), [tri_attn.zig](../zig/src/families/dsv41/tri_attn.zig#L104), [draft.zig](../zig/src/families/dsv41/draft.zig#L762)): Par4에서 드래프터가 5.05 → 8.00 ms로 뛰는 핵심 원인 중 하나. `hc_dec_max_rows` / `rowmm_max_rows` / `sparse_attn` split 임계값을 `20`으로 확장하면 즉시 **0-bit exact로 ~0.8~1.3 ms/pass** 단축 가능.
2. **`dr.mg` (512 B) Staged RDMA + Greedy Triton** ([draft.zig](../zig/src/families/dsv41/draft.zig#L411), [L527-L530](../zig/src/families/dsv41/draft.zig#L527-L530)): `dr.mg`를 `direct_bufs[3]`에 배치하고 Greedy에서도 `aux.markov_race(inv_t=0)` + Head에 기존 `fitq_linear.rmsnormRot256`([draft.zig](../zig/src/families/dsv41/draft.zig#L621-L622))을 쓰면 **0-bit exact로 ~0.35~0.55 ms/pass** 추가 단축.
3. **DSpark FP8 선형 (`330 MiB/노드`)**: `wq_a/b`, `wkv`, `wo_a/b`, `shared.{w1,w2,w3}`, `main_proj`가 여전히 8-bit FP8 + 무융합으로 매 패스 ~`1.25 ms` + `absorbMany` ~`0.45 ms`를 소모. FITQ 2.0 (`fq3/fq4`) 전환 시 **-150~185 MiB VRAM** 및 **-0.8~1.1 ms/pass** 단축 가능(타깃 출력 0-bit exact).

---

### 5.3 VRAM · Coherent RDMA Slab · 호스트 메모리 분석

현재 `fitq2-325-final-8k-bench.conf` 기준 노드당 가용 RAM이 **`4.3~4.6 GiB`**로 빠듯하여, 1 MiB 단위의 회수가 OOM/KFD userptr eviction 방어에 직결됩니다.

| 할당 대상 | 위치 | 524K (MiB) | 1M (MiB) | 0-bit Exact 회수 가능량 및 근거 |
|---|---|---:|---:|---|
| Prompt `SharedScratch` (비-`eph`) | [prompt.zig](../zig/src/families/dsv41/prompt.zig#L705-L795) | 481.9 | 481.9 | 단일 페이즈 버퍼 ~228 MiB `eph` 편입 + `pidx` 64→16 MiB(수학적 최대 16 MiB) + `blas_ws` 32 MiB 제거(BF16-out dense GEMM 추가 시) |
| Prompt `eph` + `2×Chunk` | [prompt.zig](../zig/src/families/dsv41/prompt.zig#L390-L658) | 785.0 | 785.0 | `o`(128)↔`keys`(128) 비겹침(FITQ 2.0 `n>16`은 `o` 미사용), `sh` 45→4.8 MiB, `ch/ch2`의 `e_in`+`cidx` 비중첩 **40 MiB** 공유 |
| Round `m.rd` + Drafter `m.dr` | [round.zig](../zig/src/families/dsv41/round.zig#L250-L386), [draft.zig](../zig/src/families/dsv41/draft.zig#L285-L420) | 161.1 | 231.1 | `rd` 전체(98~168 MiB) + `dr` 임시(~30 MiB)는 `eph`와 **100% 상호 배타** -> 고정 오프셋 에일리어싱으로 그래프 주소 불변 유지 (**~128~198 MiB**) |
| `m.rope_buf` | [model.zig](../zig/src/families/dsv41/model.zig#L528-L544) | 256.0 | 511.0 | 동적 컨텍스트 크기 할당(0-bit) 또는 on-the-fly `sincosf`(~1 ULP) |
| RDMA Coherent Slab | [rdma_proxy.zig](../zig/src/families/dsv41/rdma_proxy.zig#L144-L162) | 964.0 | 964.0 | `nslot` 8→2 (**-51 MiB**, 0-bit); 옵션 BF16 Prefill gather 시 **-320 MiB** |
| `m.img_buf` (양 노드) | [model.zig](../zig/src/families/dsv41/model.zig#L747) | 320.0 | 320.0 | 첫 이미지 요청 시 지연 할당 -> 텍스트 워크로드에서 **-320 MiB** (128K 설정 시 최대 -1.25 GiB) |
| 기타 상주 (`m.ix`/`w.named`, `lay.idx_proj`, `m.aio`, rank1 `m.logits`, `dr.msc.stage`) | [model.zig](../zig/src/families/dsv41/model.zig#L381-L882), [weights.zig](../zig/src/families/dsv41/weights.zig#L137-L697) | ~45+ | ~45+ | 로드 후 해제 + `idx_proj`(-5 MiB) + 1 AIO 링(-8 MiB mlock) + rank1 `m.logits` 제거(-23.7 MiB) + `msc.stage` 4× 축소(-1.5 MiB) |

- **합계 (0-bit exact만)**: 즉시 **`~505~545 MiB/노드` (524K)** / **`~575~615 MiB/노드` (1M)**, 지연 `img_buf` 포함 **`~825~935 MiB/노드`**, `m.rope_buf` + MTP 선형 양자화까지 결합하면 **`~1.2~1.6 GiB/노드`** 여유 확보 가능.

---

### 5.4 Python 툴링 성능 및 메모리 병목

1. **[build_fitq2_cache.py](../tools/dsv41-hip/build_fitq2_cache.py)**:
   - `head.weight` (`plain8`) 전체 `[129280, 5120]`를 XOR+전치 후 샤딩해 **1.3~2.0 GiB 피크 RAM** ([L371-L377, L325](../tools/dsv41-hip/build_fitq2_cache.py#L371-L377)) -> N-샤딩 선행 + `memoryview` 직접 쓰기로 `~330 MiB`로 축소.
   - `dequant_fq3_packed_to_bf16()`([L116-L142](../tools/dsv41-hip/build_fitq2_cache.py#L116-L142)) 4중 Python 루프 -> NumPy 벡터화로 ~50~100× 가속.
   - 전문가 스트리밍 루프 `.tobytes()`([L671-L672, L692](../tools/dsv41-hip/build_fitq2_cache.py#L671-L672)) -> `memoryview` zero-copy; `evict_unused_shards({0, 1, 2})`([L942](../tools/dsv41-hip/build_fitq2_cache.py#L942)) -> LRU 캐시로 일반화.
2. **[quantize_mtp_fitq2.py](../tools/dsv41-hip/quantize_mtp_fitq2.py)**:
   - `cmd_repack`([L100-L113, L437-L464](../tools/dsv41-hip/quantize_mtp_fitq2.py#L100-L113))가 120 GiB 복사 시 `POSIX_FADV_DONTNEED` / `os.copy_file_range()` 미사용으로 128 GiB UMA 페이지캐시 100+ GiB 오염.
   - `open_shards`([L296-L307](../tools/dsv41-hip/quantize_mtp_fitq2.py#L296-L307)) 핸들 미해제, 1-전문가 동기 루프 + 로깅용 `[4608, 5120]` GPU FP64 캐스트([L178-L179](../tools/dsv41-hip/quantize_mtp_fitq2.py#L178-L179)), 1.35~2.16 GiB 호스트 스트림 버퍼 사전할당.
3. **[build_fitq2_unbound_sidecar.py](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py)**:
   - 배치당 16×200 MiB = `3.2 GiB` FP64 `Hop` 상주([L519-L561](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py#L519-L561)), 로깅 전용 1,856회 `unrotate_weight` + FP64 캐스트([L569-L570](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py#L569-L570) -> 직교 불변성 이용해 회전 공간에서 바로 계산 가능), `torch.cuda.empty_cache()` 170+회 호출([L422, L488, L585](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py#L422)), `TfdsrkWriter` 8 KiB 기본 버퍼([L112](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py#L112)).
4. **[extract_fitq_vision.py](../tools/dsv41-hip/extract_fitq_vision.py)** & **[extract_engram_rank.py](../tools/dsv41-hip/extract_engram_rank.py)**:
   - Vision 추출기가 단순 `int8row→bf16` 때문에 PyTorch 전체를 import + ~17× 메모리 증폭(`aligner.w1` 47 MiB → ~800 MiB) -> 청크 NumPy로 `<16 MiB`, PyTorch 제거.
   - Engram 추출기가 128 MiB마다 동기 `fdatasync`(~700회) -> `sync_file_range(WRITE)` 또는 512 MiB~1 GiB 주기 + 최종 1회 `fdatasync`.

---

## 6. 추가 개선 가능성 및 우선순위 로드맵

### Phase A — 즉시 패치 (실버그 + 고효율 0-bit Exact 퀵윈)
1. **BUG-1~4 수정**: `build_fitq2_cache.py:532` `add()`, `engram_cache.zig:708` 프리페치 제거, `abi.h:319` `rot_pad0`, `ops.zig:43,53,63` 그리드 `count >> 3` / `count >> 2` 보정.
2. **DSpark Par4 `R=20` 및 Markov Direct 패치 (`OPT-F1`)**:
   - `aux_hc_mix_dec_d5120` 및 `rowmm_parts` 행 한도 `16 → 20` 확장 (`xs[20][KB]` = 20 KiB 또는 `R=17..20` 2-패스), `sparseAttn` `R=20` 시 `sp=4` 유지.
   - `dr.mg` (512 B)를 `direct_bufs[3]`에 편입, Greedy `aux.markov_race(inv_t=0)` 사용, Draft LM Head에 `fitq_linear.rmsnormRot256` 적용.
   - **기대 효과**: Par4 `draft_ms` `8.00 → ~6.3~6.8 ms`, 1S `5.05 → ~4.5~4.7 ms` (**0-bit exact**).
3. **GPU 커널 ISA/LDS 퀵윈 (`OPT-F2`)**:
   - `tf_ds_fq2_attn_merge_rope_rot_b128`: `tf_ds_gconst`/`tf_ds_gmut` 전환 (`flat_ld/st 26 → 0`).
   - `aux.hc_mix_dec`: `s_cp[16][5]` 320 B 제거 (`16,704 → 16,384 B`, 점유율 **+33%**).
   - `aux.gate_logits` / `aux.index_dec`: XOR swizzle (`40,960 / 35,360 → 32,768 B`, 점유율 **+33%**) + `index_dec` `cb_sh` 시프트.
   - `aux_rope.hip`: `pow2_ceil` 역수 곱셈 치환 (`20 v_div_scale → 0`, **0-bit exact**).
   - `fitq2_linear.hip`: 에필로그 `epi_swz = (sub_lane & 7) << 2` 활성화 (8~16-way 뱅크 충돌 제거).
   - `aux_attn.hip`: `tf_ds_wave_rot_quant_b128` 호출로 통합 (`40 ds_bpermute → 0`).
4. **메모리 아레나 통합 및 상주 누수 회수 (`OPT-F3`)**:
   - `eph`에 Prompt Phase-B + `Round` + `Drafter` 임시 버퍼 고정 오프셋 에일리어싱, `pidx` `64→16 MiB`, `ch/ch2` `e_in`/`cidx` 공유, 로드 후 `m.ix`/`w.named` 해제, `lay.idx_proj` 조건부 스킵, `nslot=2`, AIO 1링 공유, rank1 `m.logits` 제거, 지연 `m.img_buf`.
   - **기대 효과**: **+505~545 MiB/노드 (524K) / +575~615 MiB/노드 (1M)** 즉시 회수, 지연 `img_buf` 포함 **+825~935 MiB/노드** (**0-bit exact**).
5. **불필요 런치·동기화 정리 (`OPT-F4`)**:
   - `fill8Async(ch.invalid)` 43회 제거, `absorbMany`를 `head_meta` D2H 이후로 분리(`~0.4 ms` TTFT/ITL 개선), `prompt.zig:1132` L0/1/14 `.q2` 융합, `exact.bf16Scale` 융합.

### Phase B — 중규모 아키텍처 최적화 (0-bit Exact / 타깃 0-bit Exact)
1. **DSpark MTP 선형 FITQ 2.0 (`fq3/fq4`) 양자화 + MTP `fq2` MoE 특화 (`OPT-F6`)**:
   - `quantize_mtp_fitq2.py`를 확장해 `mtp.{0..2}`의 FP8 선형(`330 MiB/노드`)까지 FITQ 2.0으로 변환하고 `draft.zig`에서 융합 FITQ 경로 활성화 + `fitq2_moe.hip`에 `kMoeFq2` 단일코드 특화 경로 추가.
   - **기대 효과**: **-150~185 MiB/노드 VRAM**, **1S `draft_ms` ~3.4~3.8 ms / Par4 ~5.3~5.8 ms** (타깃 출력 0-bit exact).
2. **Decode `hc_finish_c_rot_q{1,2}` 확장 + 잔여 Triton 17개 HIP 대체 (`OPT-F7`)**:
   - 현재 활성 상태인 Triton 17개(`_hc_finish_s`, `_hc_post`, `_collapse_norm`, `_collapse`, `_rmsnorm`, `_rowmm2`, `_rowmm2r`, `_topk_sel`, `_topk_finish`, `_score_keys`, `_tap`, `_score`, `_finish`, `_pick`, `_sparse_attn_merge`, `_hc_post_only`, `_hc_sinkhorn`)를 네이티브 HIP로 완전 이관 + Ratio-2 KV 압축 7→1 융합.
   - **기대 효과**: Decode **-65~75 런치/라운드**, **~26 MiB DRAM/라운드 절감** (~1.0~1.6 ms/라운드) + **외부 Triton AOT 202개 커널 및 `aot_build.py` 빌드 의존성 완전 제거**.
3. **`fitq2_moe.hip` / `fitq2_linear.hip` 심층 커널 개선 (`OPT-F5`)**:
   - `gateup_pre`를 `down_pre`와 동일한 Ping-Pong 단일-디코더 구조로 리팩터링(`32.3 → ~16 KiB` L0 I$ 적중, 배리어 `320 → 160`), `Fq2WaveTotSc` 토큰당 1회 사전계산, `combine`/`combine_add` VGPR `132 → ~64` 축소, `head_plain8` NT 로드 A/B, `aux.markov_race` 열 분할, `vision` `patch_embed` 패딩(`588→608/640`) + `quant_rht128_row` 1-패스화.
4. **코드베이스 중복 정리 (`OPT-F8`)**:
   - `tools/dsv41-hip/fitq2_common.py` 추출 + `extract_fitq_vision.py` FITQ 2.0 v2 지원(무-PyTorch) + `cmd_repack` `copy_file_range`/`POSIX_FADV_DONTNEED`.
   - `llm.sh` FITQ 2.0 기본화 및 FITQ 1.0/1.5 제거(Mistral 5는 별도 플러그인 분리), `serve.conf`/`serve_lib.sh` `TF_DS_L2_PREFETCH_MIB` 노출 및 죽은 `verify_inputs.sh` 정리.
   - HIP 공통 헬퍼 `fitq_common.cuh` 통합 + Zig 죽은 `sendOf` 필드·미사용 함수 제거.

### Phase C — 선택적 트레이드오프 검토 항목
1. **BF16 TP AllGather (옵트인 플래그)**: Coherent RDMA Slab **-320 MiB/노드** + RDMA 대역폭 2× 절감 (합산 전 BF16 라운딩 ~1 ULP, KLD 게이트로 검증).
2. **`m.rope_buf` on-the-fly `sincosf` 또는 동적 사이징**: **-256 MiB (524K) / -511 MiB (1M)/노드** 회수 + RoPE DRAM 읽기 제거.
3. **Draft 전용 `fq4` LM Head**: Phase A/B로 700+ MiB 확보 후, 드래프터 시간의 30%(`1.52 ms`)를 차지하는 `w.head` (`plain8`, 316 MiB)에 대해 `fq4` 드래프트 헤드(`160 MiB`)를 옵션 제공하면 **1S `draft_ms` 추가 -0.75 ms** (타깃 출력 0-bit exact).
4. **`-Dfitq2-codes=325bpw` 빌드 옵션**: `fitq2_linear.hip` 84개 중 3.25bpw 실사용 32개만 컴파일 시 `.hsaco` `1.22 MiB → ~450 KiB`, 빌드 시간 및 코드 캐시 압력 대폭 감소(타 bpw 호환성은 기본값 `all`로 유지).

---

## 검증 게이트 기준 (패치 적용 시)
- **호스트/정적**: `zig build test` + `tf-hip-kit verify` (`0 spills`) + `tf-hip-kit isa-lint` (`0` 미승인 FP16 mixed-FMA) + `llvm-objdump` (`flat_load/store == 0`).
- **GPU 단위**: `tools/dsv41-hip/run_gpu_tests.sh` (`smoke`, `abi_test`, `glue_test` 0-bit row-0 invariance).
- **2노드 통합**: 0-bit exact 항목은 8/8 `token_sha` 완전 일치 + full-vocab KLD `kl_mean == 0.0, top1 == 1.0`; 미세 손실/MTP 항목은 `first_light` + 3-prompt 1S/Par4 수용률·`draft_ms`·`MemAvailable` A/B 측정.
