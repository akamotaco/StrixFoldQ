# Pure FITQ 2.0 (`3.25 bpw`) 특성 분석 및 최적화 여지 보고서

> **구현 반영 현황 (`2026-12-29`, `cd1d20ba1`)**: 본 사전 분석(`f812778bd` 스냅샷) 이후 수행된 Track 1–4-B+ 실측 최적화, `rocprofv3` 프로파일링, `0` Triton / `0` FP8 전환 및 정리 패스 결과는 **[`FITQ2-ENGINEERING-REPORT.md`](FITQ2-ENGINEERING-REPORT.md)**에 정리되어 있습니다.

- **작성일**: 2026-12-29 UTC
- **대상**: `/home/ubuntu/ai/StrixFold` (`feat/dsv41-fitq2` @ `f812778bd`, MTP fq2 커밋 `b00d05469` 포함)
- **배포 kit (ISA/manifest 분석 기준)**: `~/tfp/deploy/ea01f58d410b` (`native-hip/share/tensorfold/hip/gfx1151/dsv41`)
- **체크포인트**: `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw` + StrixFold companion pack (`fq2` MTP, Vision, Unbound v2)
- **하드웨어**: 2× Beelink GTR9 Pro (AMD Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`, 128 GB LPDDR5X ×2, 80G USB4-over-RDMA)
- **방법**: 코드 정독 + 실제 rank cache 메타데이터/`desc` 디코딩 + 배포 `.hsaco`의 `llvm-objdump -d --mcpu=gfx1151` ISA 분석 + manifest 리소스(VGPR/SGPR/LDS/spill) 확인. 런타임 프로파일링(`rocprofv3`)은 아직 미수집 상태(`~/tfp/fitq2_prof/base` 비어 있음).

---

## 0. 요약 (TL;DR)

현재 Pure FITQ 2.0 경로는 이미 상당히 최적화되어 있다(193커널 0 spill, prefill 2,353~2,380 tok/s @120W, MTP `fq2`로 -1.97 GiB/node, `draft_ms` -10.5~13.6%). 남은 코드 레벨 여지는 아래 순서로 크다.

| 우선순위 | 항목 | 근거 | 기대 효과 |
|---|---|---|---|
| **P0** | MoE 커널의 **런타임 code dispatch 제거**(템플릿 특수화) | `Fq2MoeDecodeFromRaw`가 decode/prefill 내부 K-루프에서 호출됨. ISA에 루프 내 branch chain 존재 | decode+prefill MoE, 0-bit 무손실 |
| **P1** | Prefill MoE **BM=64 → 128** 타일 | 4096행 half-chunk에서 expert당 평균 64토큰 → BM=64는 가중치를 ~1.5회 재읽기, BM=128은 ~1.0회 | prefill 가중치 트래픽 -30~35% |
| **P2** | `gateup_pre` **ping-pong/배리어 감소** | 현재 Block-128당 8 barrier, `down_pre`는 ping-pong으로 4 barrier | prefill MoE 지연 감소 |
| **P3** | Decode MoE **부하균형 + 호이스팅** | `gateup_dec` R=1 54블록(14 CU 2블록/26 CU 1블록), `rowAt`/`Fq2WaveTotSc` 중복 | decode MoE 수 % |
| **P4** | Prefill linear **plain8 BM=256 변형**, swizzle 튜닝 | plain8 `wo_a`는 BM=128만 존재, `wq_a/wkv`도 BM=128 | prefill 가중치 트래픽 감소 |
| **P5** | 마이크로(`rot_in_route` half-idle, combine 소형 grid, MTP attn/shared 양자화) | 코드/구조 확인 | 소폭 |

**핵심 결론**
- Decode는 이미 **~4.6 GB/token을 ~23 ms에 읽어 ~200 GB/s**로 LPDDR5X 한계에 근접해 있어, 커널만으로 큰 폭 개선은 어렵다. **바이트 절감(양자화) 또는 MTP acceptance/draft 개선**이 더 큰 레버다.
- Prefill은 MoE 가중치 재읽기와 code dispatch로 아직 여지가 크다(P0+P1+P2).
- 모든 커널 변경은 0-bit row invariance / KLD / full SHA로 검증 가능하다.

---

## 1. FITQ 2.0 특성 (실측 `fitq2-325` 기준)

### 1.1 포맷/연산 구조

- **16×16 V4 타일 + mixed-code**: 타일당 `W`개의 u32 워드(코드별 6~64개). 각 lane `r∈[0,15]`이 row `r`의 워드를 들고, half-wave `__shfl` + `v_alignbit_b32` + LCG 상수(`kFq2K0/K1`)로 16개 int8 가중치를 복원한다.
- **코드별 특성** (`fitq2_moe.hip:29`, `fitq2_linear.hip:22`):

| 코드 | W | q 범위/부호 | 비고 |
|---|---:|---|---|
| `fq0p75` | 6 | V16_TERN, `centre=1.0` | MoE 전용 |
| `fq1` | 8 | U4_V8, `centre=7.5` | MoE 전용 |
| `fq1p25` | 10 | Q2, `centre=15.0` | MoE 전용 |
| `fq1p5` | 12 | Q2, `centre=15.0` | MoE 전용 |
| `fq1p75` | 14 | Q2, `centre=15.0` | MoE 전용 |
| `fq2` | 16 | Q3, `centre=22.5` | MoE 전용 |
| `fq2p5` | 20 | Q3, `centre=22.5` | MoE 전용 |
| `fq3` | 24 | Q2+1f, `centre=19.0` | MoE 전용 |
| `fq3p5` | 28 | Q2+2f, q≤42, `c_shift=21.0` | MoE/linear 공용 |
| `fq4` | 32 | Q3+2f, q≤57, `c_shift=28.5` | MoE/linear 공용 |
| `fq5` | 40 | Q3+3f, signed i8 `^0x80`, `c_shift=-13.5` | linear 전용 |
| `fq5p5` | 44 | Q3+4f, signed i8 `^0x80`, `c_shift=-30.5` | linear 전용 |
| `fq6` | 48 | Q4+4f, signed i8 `^0x80`, `c_shift=-8.0` | linear 전용 |
| `plain8` | 64 | pre-XOR signed int8 | unpack ALU 0, 8 bpw |

- **Block-128 A8 활성 양자화**: 입력을 WHT128 + `sign_in` 회전 후 128원소 블록마다 `amax/127` scale과 int32 sum을 생성. `s_row`는 FP32, `unit`/`centre`는 텐서/전문가별 상수.
- **Factored-centre 에필로그**: `y = (acc - centre·Σ(scale_a·sum_a)) · unit · s_row`. decode는 K-루프 밖에서 `Fq2WaveTotSc`로 `sum_sc`를 한 번 계산하고, prefill은 루프 안에서 누적한다.
- **WHT128 rot_in/rot_out + sign 벡터**: 입력 회전은 앞 커널 에필로그에 융합(`rmsnorm+rot`, `attn merge+rope+rot`, `wo_a→wo_b rot`, `shared SwiGLU→w2 rot`, MoE `gateup→mid rot`). head는 `rot_out=1`.
- **gfx1151 최적 레이아웃**: 빌더가 타일을 output-major `[N/16, K/16, W]`로 재배열 → decode에서 단일 행 K-스윕이 연속 메모리. `plain8`은 pre-XOR signed int8 타일.
- **TP=2**: routed expert는 `inter=1152`(9 Block-128)로 정확 분할. gate_up은 gate/up 각 1152행, down은 K=1152.

### 1.2 실제 체크포인트 구성 (rank당)

| 항목 | 용량 | 비고 |
|---|---:|---|
| Routed experts `gu_streams` | 71.69 GB | 40L×384E, 평균 **3.217 bpw** |
| Routed experts `down_streams` | 37.59 GB | |
| Dense linears (`wq_a`/`wkv`/`wq_b`/`wo_a`/`wo_b`/shared/engram) | ~3.4 GB | `wo_a`/`wq_a`/`wkv`/engram=`plain8`, `wo_b`=`fq6`, `wq_b`=`fq5p5`, shared=`fq4` |
| head (`plain8`) | 0.33 GB | `rot_out=1` |
| embed (`int8row`) | 0.66 GB | |
| MTP (`fq2` experts + FP8 attn/shared) | 2.2 GB | 3 레이어 ×128 experts, 모두 `fq2` |

**전체 레이어 코드 분포** (40L×384E, `desc` 디코딩 실측):
- gate_up: `fq3p5` 41.6%, `fq3` 29.0%, `fq4` 11.9%, `fq2p5` 6.6%, `fq2` 4.9%, `fq1p75` 3.7%, `fq1p5` 2.3%
- down: `fq3p5` 40.4%, `fq3` 24.8%, `fq4` 22.1%, `fq2p5` 6.0%, `fq2` 4.4%, `fq1p75` 1.8%, `fq1p5` 0.5%
- L0는 저비트(`fq1p5/fq1p75/fq2`), L10~39는 `fq3/fq3p5/fq4` 중심.

### 1.3 Decode 바이트 예산 (R=1, top_k=6)

| 구성 | rank당 / token | 비중 |
|---|---:|---:|
| Routed MoE (6 experts × avg 7.12 MB × 40L) | **1.71 GB** | 37% |
| Dense linears (`wo_b` 0.70 + `wo_a` 0.67 + `wq_b` 0.63 + shared 0.35 + `wq_a` 0.26 + engram 0.16 + `wkv` 0.10) | **2.87 GB** | 63% |
| 합계 (+head/round) | **~4.6 GB** | |

→ ~200 GB/s에서 ~23 ms/token(AR ~43 tok/s)으로, **decode는 순수 메모리 대역폭 바운드**다. `plain8`(wo_a/wq_a/wkv/engram/head)이 토큰 바이트의 약 33%를 차지한다.

---

## 2. 현재 구현 상태 (이미 잘 된 것)

- `fitq2_moe.hip`: decode `gateup_dec`(KSplit4, 2-pass, 16KB LDS, 82 VGPR), `down_dec`(KSplit3, 8KB LDS, 72 VGPR), prefill `gateup_pre`(BM64/BN128/BK128, 17.7KB LDS, 120 VGPR), `down_pre`(BM64/BN128/BK32 ping-pong, 12KB LDS, 130 VGPR), `combine_bf16` NT-load, fused `rot_in_route`.
- `fitq2_linear.hip`: 코드별 템플릿화된 decode(sdot4 M≤8 / WMMA16 M=9..16)와 prefill(BM64/128/256), `rmsnorm_rot`, `attn_merge_rope_rot`, `woa→wo_b` 융합, `shared SwiGLU→w2 rot` 3-in-1, `head_plain8_m32` 1-pass.
- 엔진: decode에서 shared expert를 먼저 실행해 `fsc.act_*` 재사용(`round.zig:885`), prefill에서 MoE/shared `rot_in` 공유(`prompt.zig:1784`), MTP `fq2` dispatch(`draft.zig:774`), Unbound v2 sparse override(`weights.zig`).
- 검증: 193/193 커널 0 spill, 0-bit row invariance, KLD/SHA 검증 체계 구비.
- 최신 실측(README, deploy `c53018006eff` / kit `f83f8b78787d`): cold prefill 19.4K/48.2K = **2,353 / 2,380 tok/s** @120W(140W: 2,456 / 2,503), 1-stream decode code **86.69 tok/s** / 3-prompt avg **62.64 tok/s**(acceptance 75.18%, drafter 5.05 ms/pass), Par4 **~90 tok/s agg**(acceptance 77.97%, drafter 8.00 ms/pass), weights/node **108.25 GiB**.

---

## 3. 최적화 여지 상세

### P0. MoE 커널 런타임 code dispatch 제거 (템플릿 특수화) — 가장 확실

**문제**: `Fq2MoeDecodeFromRaw(code_uni, ...)`가 `Fq2MoeDecAccum`의 K-루프 안(`fitq2_moe.hip:459,489`)과 `gateup_pre`/`down_pre` 루프 안(`fitq2_moe.hip:1183,1193,1217,1226`, `704`)에서 호출된다. 이 함수는

```cpp
if (code == kMoeFq3p5) ...
if (code == kMoeFq3) ...
if (code == kMoeFq4) ...
if (code == kMoeFq2) ...
if (code == kMoeFq2p5) ...
// common path: fq0p75 / fq1p75 / fq1 / fq1p25 / fq1p5
```

체인이라 타일 decode마다 1~8회 branch가 발생한다(실제 모델 기준 `fq3p5` 1회, `fq3` 2회, `fq4` 3회, `fq2` 4회, `fq2p5` 5회, L0의 `fq1p5/fq1p75`는 ~8회).

**실측 근거**: 배포된 `fitq2_moe` hsaco를 `llvm-objdump -d --mcpu=gfx1151`로 확인한 결과:

| 커널 | instruction 수 | backedges | hot loop 내 branch chain |
|---|---:|---:|---|
| `tf_ds_fq2_moe_gateup_dec` | 2,419 | 26 | m==1 루프 `0x6674–0x7164` (2.8 KB) 내 존재 |
| `tf_ds_fq2_moe_down_dec` | 1,882 | 25 | 존재 |
| `tf_ds_fq2_moe_gateup_pre` | 5,676 | 37 | 존재 (33 KB 코드) |
| `tf_ds_fq2_moe_down_pre` | 2,570 | 21 | 존재 |

**제안**: `code`는 expert/block 단위로 uniform(`__builtin_amdgcn_readfirstlane`)이므로, 블록 진입 시 한 번만 `switch(code)` 하고 각 case에서 `template <int Code>`로 특수화된 `Fq2MoeDecAccum<Code,...>` / prefill 루프를 호출한다. 실제 모델은 gate_up/down 각각 7개 코드를 쓰지만, 상위 3개(`fq3p5/fq3/fq4`)만 특수화해도 대부분 커버되며 나머지는 generic fallback으로 두면 된다.

**부수 효과**: hot loop 코드 크기 축소(I-cache), 상수 레지스터화, `dt` 루프 unroll 가능성, VGPR 압력 완화.

**검증**: 0-bit row invariance(`glue_test`), KLD, full SHA. 컴파일 후 VGPR/spill/isa-lint 확인.

---

### P1. Prefill MoE BM=64 → BM=128 타일 (가중치 재읽기 감소)

**현재**: `PREFILL_CHUNK=8192`, `PREFILL_SPLIT=256` → `chunkCapsFor`가 `{4096,4096}`으로 split-zip. 각 half-chunk는 4096행, `slots=4096×6=24576`, expert당 평균 **64토큰**이다.

| 타일 | expert당 타일 수 (평균) | 가중치 재읽기 |
|---|---:|---:|
| BM=64 (현재) | `ceil(cnt/64)` ≈ 1.5 | ~1.5× |
| BM=128 (제안) | `ceil(cnt/128)` ≈ 1.0~1.05 | ~1.0× |

Routed expert 가중치는 레이어당 2.73 GB(gu+down), 40L 기준 half-chunk당 약 **164 GB → 109 GB**로 줄어든다(swizzle/L2 재사용을 감안해도 L2 트래픽과 블록 수가 함께 감소). 또한 `max_tiles`가 줄어 early-return 블록도 감소한다.

**구현 포인트**:
- `fitq_experts.zig:237` `max_tiles = min(slots, e_local + (slots+63)/64)` → `/128`
- `promptFq2RunPrepped`의 `max_group=64` → 128 (`Fq2RouteBlock<true>`의 `t_idx<<16` 인코딩은 그대로 사용 가능)
- `gateup_pre`/`down_pre`에 BM=128 변형 추가. LDS/점유율 유지가 관건:
  - `down_pre`: BM=128, BN=128, BK=32 ping-pong이면 `b[2][8][16]`(8KB)+`a[2][8][16]`(8KB)=16KB로 현재 12KB에서 소폭 증가. Block 512(4wm×4wn)로 32토큰/wave 유지 시 VGPR은 현재와 유사.
  - `gateup_pre`: BM=128, BK=64 ping-pong이면 `b`/`a` 각 8KB×2=32KB → 점유율 하락 가능. BK=32 ping-pong(총 16KB) 또는 단일 버퍼 유지 후 비교 필요.
- 대안: BM=64를 유지하되 `PREFILL_SPLIT`/`PREFILL_CHUNK` 조합 재평가(whole 8192면 expert당 128토큰 → BM=128에서 타일 수가 더 줄어듦). 단, scratch VRAM(cap 8192)이 2배가 되므로 `MemAvailable 4.3 GiB` 예산 확인 필요.

---

### P2. `gateup_pre` ping-pong / 배리어 감소

**현재**: `gateup_pre`는 Block-128마다 4 stage(gate half0/1, up half0/1) × 2 `__syncthreads()` = **8 barrier**. `down_pre`는 Stage 2에서 BK=32 ping-pong으로 전환되어 **step당 1 barrier(Block-128당 4)**다.

- `gateup_pre`도 BK=64 또는 BK=32 ping-pong으로 전환하면 weight decode와 WMMA를 겹치고 barrier를 절반으로 줄일 수 있다.
- 단, 현재 17,664 B LDS → 3 WGs/CU. double-buffer `a`(+8KB) 시 24KB → 2 WGs/CU로 점유율이 떨어지므로, **BK=32 ping-pong(총 ~16KB 유지)** 또는 `a`만 2-buffer + `b` 유지 조합을 벤치마크로 비교하는 것이 좋다.
- 에필로그도 `wm_p × j` 4그룹 × 2 barrier = 최대 8 barrier이므로, `sh.epi` 레이아웃을 조정해 barrier를 줄일 여지가 있다.

---

### P3. Decode MoE 부하균형 및 호이스팅

1. **`gateup_dec` CU 불균형 (R=1)**: grid `(inter/128=9, slots=6)` = 54블록. 512t/16KB LDS → CU당 4 WG 수용 가능(160 슬롯)이므로 54블록은 한 번에 뜨지만, 40 CU 중 **14 CU가 2블록, 26 CU가 1블록**을 받아 최대 CU 작업량이 2배가 된다. gate/up을 별도 블록으로 분리(`grid.x=18`, 각 블록 1-pass)하면 108 half-block → 최대 3 half/CU = 1.5 full-block 상당으로 약 **25% 개선 여지**(계산/issue-bound일 때). 또는 persistent work-queue.
2. **`down_dec` tail**: grid `(40, 6)` = 240블록, 384t/8KB LDS → CU당 5 WG(200 슬롯) → 40블록 tail wave. Block 크기/KSplit 조정 또는 persistent grid 검토.
3. **`rowAt(i)` 중복 로드**: `Fq2MoeDecAccum`의 m>1 경로에서 `ContiguousRows=false`(gateup_dec)일 때 `rowAt(i)`가 dt 루프와 scale 루프에서 매번 `rows_token[start+i]`를 global load + readfirstlane 한다(`fitq2_moe.hip:432-437, 495-505`). m==2는 레지스터 2개로 hoist, m=3..8은 블록 시작 시 shared `s_rows[kMaxGroup]`에 복사해 LDS로 읽으면 SGPR 압력 없이 제거 가능하다.
4. **`Fq2WaveTotSc` 중복 호출**: `gateup_dec`에서 pass 0/1 각각 token마다 호출(`fitq2_moe.hip:957`). pass 루프 전에 한 번 계산해 shared `s_ct[kMaxGroup]`에 저장하면 절반으로 줄어든다.
5. **P0 특수화와 함께** `dt` 루프 unroll(현재 `#pragma clang loop unroll(disable)`)을 시도할 수 있다. `gateup_dec` VGPR 82 → 96 이하 유지 시 16w/SIMD 유지.

---

### P4. Prefill linear BM=256 변형 및 swizzle 튜닝

- **plain8 `wo_a`는 BM=128만 존재**: `DEFINE_FQ2_WOA_WIDE(plain8, kFqPlain8, 128, 12)`뿐이고 `fq2WoaWideKernel`/`fq2WoaRotQKernel`이 plain8 bm=256에 null을 반환한다. `wo_a` plain8은 rank당 672 MB로 가장 큰 dense linear이며, BM=256 변형을 추가하면 M-block 수가 32→16으로 줄어 가중치 재읽기가 절반이 된다(현재 fq4 BM=256은 190 VGPR로 높지만 plain8은 unpack ALU가 없어 VGPR이 더 낮을 가능성).
- **`wq_a`/`wkv` plain8**도 `pre128_plain8`만 있고 BM=256 변형이 없다(합 367 MB/rank). `DEFINE_FQ2_PRE_WIDE`에 plain8 BM=256을 추가해 `launchFq2`에서 rows≥256 & blocks≥64 조건으로 선택하면 유사한 이득.
- **`wo_b`(fq6, 697 MB) / `wq_b`(fq5p5, 625 MB)**도 BM=256 변형이 없다. fq4 BM=256의 190 VGPR을 감안하면 fq6/fq5p5는 VGPR 초과 위험이 있어, BM=256용 VGPR 절감(예: `IM_TILES` 처리 방식 변경) 또는 BM=128 유지가 나을 수 있다. 우선 plain8부터 시도.
- **swizzle `group_m=4`** (`tf_ds_tile_swizzle(bid, num_m, num_n, 4, ...)`, `fitq2_linear.hip:2089` 부근): L2/MALL 32MB에서 가중치 재사용을 위해 4 vs 8 튜닝 여지. `pre_body`(BM64)는 8 사용.
- **decode `wo_a` plain8 grid `(8,4)=32블록`**: 40 CU 중 8 CU 유휴. 64-row block 변형(grid.x=16 → 64블록)이나 K-split으로 CU 충진을 높일 수 있는지 마이크로벤치 필요(단, 대역폭 포화 상태면 이득 제한).

---

### P5. 마이크로 및 모델 레벨

- **`rot_in_route_b128` half-idle**: Block 512인데 rotation 블록은 `tid>=256`이 즉시 return → 절반의 wave만 활성(`fitq2_moe.hip:847`). R=1~4는 미미하지만 R=16(Par4)에서는 17블록 중 16블록이 절반 유휴. R이 클 때는 `rot_in`(256t) + `dec_route`(512t) 분리 또는 256t routing 변형이 유리할 수 있다.
- **`combine` 소형 grid**: R=1에서 `grid.x=ceil(1280/256)=5`블록뿐이라 5 CU만 사용. Block 128로 grid.x=10 등 세분화 여지(절대 시간은 작음).
- **MTP 잔여 최적화**: MTP routed experts는 이미 `fq2`(2.2 GB/rank 중 ~1.7 GB)로 전환됨. MTP attn/shared는 아직 FP8(~0.5 GB/rank)이므로 `fq4/fq5`로 재양자화하면 `draft_ms`(현재 5.05 ms/pass)를 추가로 줄일 수 있다. 단, MTP는 target이 검증하므로 품질 리스크는 낮지만 acceptance 변화는 측정 필요.
- **모델 레벨(코드 외)**: `plain8` dense(`wo_a` 0.67 + `wq_a` 0.26 + `wkv` 0.10 + `engram` 0.16 + `head` 0.33 = ~1.52 GB/token/round)을 `fq6`(6 bpw)로 재양자화하면 decode 바이트를 ~0.38 GB/token(-8%) 줄일 수 있다. 다만 FITQ 1.5 경험상 `wq_a/wkv/engram`은 품질 민감도가 높아 KLD 검증 필수이며, `wo_a`는 `rot_in=1024` fq4가 유리했던 이력이 있다.

---

## 4. 측정·검증 제안

1. **먼저 프로파일링**: `fitq2-325-prof-base.conf`(rocprofv3 래퍼)가 준비되어 있으나 `~/tfp/fitq2_prof/base`가 비어 있다. 현재 HEAD 기준으로 decode(R=1/R=16)와 prefill(4096행 half-chunk) 트레이스를 수집해 `gateup_dec`/`down_dec`/`gateup_pre`/`down_pre`/linear 커널의 실제 점유율을 확인한 뒤 P0/P1 우선순위를 확정하는 것이 좋다.
2. **0-bit 검증**: P0/P1/P2는 수학적으로 동일하므로 `glue_test` row-0 invariance, `fitq-eval` KLD, full SHA로 검증.
3. **커널 리소스**: 변경 후 manifest의 VGPR/SGPR/LDS/spill과 `isa-lint` 확인. 특히 P1/P2에서 LDS 증가로 점유율이 떨어지지 않도록 주의.
4. **마이크로벤치**: decode MoE(R=1/4/16)와 prefill MoE(M=4096)를 분리 측정해 P0/P1/P3의 순수 효과를 분리.

---

## 5. 추천 진행 순서

1. **rocprofv3 트레이스 수집** — 현재 FITQ 2.0 병목 분해 확인
2. **P0: MoE code 템플릿 특수화** — 0-bit 무손실, 리스크 낮고 decode/prefill 모두 이득
3. **P1: prefill MoE BM=128** — prefill 최대 여지, LDS/VGPR 설계 검증 필요
4. **P3: decode MoE 부하균형 + rowAt/WaveTotSc 호이스팅**
5. **P2: gateup_pre ping-pong**, **P4: plain8 BM=256/swizzle**
6. **P5: 마이크로 + MTP attn/shared 양자화**

---

## 부록: 주요 파일/라인 참조

### 커널 (`zig/kernels/hip/dsv41/`)

| 파일 | 위치 | 내용 |
|---|---|---|
| `fitq_common.cuh` | L1–283 | WHT128, Block-128 A8 quant, FITQ 2.0 LCG 상수/alignbit, BF16 pack, SwiGLU clamp |
| `fitq2_moe.hip` | L29–60 | MoE code enum / tile words |
| | L144 | `Fq2MoeDecodeFromRaw` (런타임 code dispatch) |
| | L406 | `Fq2WaveTotSc` |
| | L422 | `Fq2MoeDecAccum` (decode K-loop) |
| | L691–760 | `Fq2DownPreBody` (BK=32 ping-pong) |
| | L847 | `tf_ds_fq2_moe_rot_in_route_b128` (Block 512, rotation은 256t만 활성) |
| | L897 | `tf_ds_fq2_moe_gateup_dec` |
| | L995 | `tf_ds_fq2_moe_down_dec` |
| | L1069 | `tf_ds_fq2_moe_gateup_pre` (BM=64, 8 barrier/Block-128) |
| | L1305/1309 | `tf_ds_fq2_moe_down_pre` / `_bf16` |
| | L1314–1327 | `combine` / `combine_add` / `combine_bf16` |
| `fitq2_linear.hip` | L22–34 | linear code enum / tile words |
| | L56–76 | `Fq2FetchRaw` (코드별 로드) |
| | L88–226 | `Fq2UnpackTile` (코드별 unpack) |
| | L895 | `tf_ds_fq2_dec_body` (decode, M≤8 sdot4 / M=9..16 WMMA16) |
| | L1090 | `tf_ds_fq2_pre_body` (BM=64) |
| | L1480 | `tf_ds_fq2_head_plain8_m32_f32` (M≤32 1-pass head) |
| | L1664 | `tf_ds_fq2_dec_small2_body` (wq_a+wkv / shared w1+w3) |
| | L2055 | `tf_ds_fq2_pre_wide_body` (BM=128/256) |
| | L2520 | `tf_ds_fq2_shared_swiglu_rot_q_pre128_fq4` |

### 엔진 (`zig/src/families/dsv41/`)

| 파일 | 위치 | 내용 |
|---|---|---|
| `fitq_experts.zig` | L192 | `decodeFq2Prep` |
| | L205 | `decodeFq2RunPrepped` (gateup_dec/down_dec/combine launch) |
| | L231–240 | `promptFq2RunPrepped` (`max_tiles`, `max_group=64`) |
| `fitq_linear.zig` | L281 | `launchFq2` (decode/prefill/head 분기) |
| | L344/373 | `rotQuantB128` / `rotQuant2B128` |
| | L629 | `launchWoa` (wo_a decode grid `(n/128, groups)`) |
| | L727 | `woaWobDecFromAttnParts` (decode wo_a→wo_b 융합) |
| | L964 | `pairSmallBf16` (wq_a+wkv) |
| | L1126 | `sharedSwigluFusedWithIn` (shared expert decode) |
| | L1366 | `woaWobPreFused` (prefill wo_a→wo_b 융합) |
| `round.zig` | L869–899 | decode MoE: shared 먼저 실행 후 routed MoE accumulate |
| `prompt.zig` | L1745–1810 | prefill MoE: shared/MoE rot_in 공유 및 split |
| `draft.zig` | L774–782 | MTP routed experts FITQ 2.0/Q4_0 dispatch |
| `weights.zig` | L385–440 | FITQ 2.0 experts 로드(override 포함) |

### 실측 데이터

- rank cache: `/home/ubuntu/models/tf-port/fitq2-325/rank1/rank-cache/rank1of2-fitq2-325.bin` (118,343,823,520 B, 3,787 entries)
- MTP sidecar: `/home/ubuntu/models/tf-port/fitq2-325/sidecars/rank1of2-mtp-full-fq2.bin` (2,204,649,263 B, 142 entries; experts 3×128 all `fq2`)
- 배포 kit manifest: `/home/ubuntu/tfp/deploy/ea01f58d410b/native-hip/share/tensorfold/hip/gfx1151/dsv41/manifest.json`
- ISA 덤프(분석용): `/tmp/fq2_moe.isa`
