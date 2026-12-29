# StrixFold 서버 실행 옵션 가이드 (`llm.sh` · `serve.conf`)

2노드 AMD Strix Halo (`gfx1151`, 2 × 128 GB) 환경에서 **`~/llm.sh`** 및 **[`tools/dsv41-hip/serve.conf`](../tools/dsv41-hip/serve.conf)**로 제어할 수 있는 모든 서버 실행 옵션과 각 선택지의 **장단점·트레이드오프**를 한눈에 정리한 문서입니다.

> **옵션 적용 우선순위**: `~/llm.sh start` CLI 플래그 > 환경변수(`INDEX_APPROX=...` 등) > `llm.sh` 기본값 > `serve.conf`
> 대화형 메뉴(`~/llm.sh`)에서도 주요 옵션을 선택할 수 있으며, 기동 후 현재 적용 상태는 `~/llm.sh status`의 `프로필:` 한 줄에서 바로 확인됩니다.

---

## 빠른 시작: 상황별 추천 조합

```bash
# 1) Pure FITQ 2.0 3.25bpw 표준 권장 (fq2 MTP + 1M 풀 + 1.0G RAM/64G NVMe 캐시 + Mode 3 인덱서)
~/llm.sh start 524k --fitq2

# 2) Pure FITQ 2.0 3.25bpw 비검열 Unbound v2 + 저소음 균형 팬 (Beelink GTR9 Pro)
~/llm.sh start 524k --fitq2-unbound --thermal=balanced-120w

# 3) 장문 프리필 최대 속도 (140W 부스트 — Beelink GTR9 Pro 전용)
~/llm.sh start 524k --fitq2 --thermal=boost-140w

# 4) 0-bit 완전 정확 검증 모드 (Exact BF16 인덱서, 패널티 OFF)
~/llm.sh start 524k --fitq2 --index-approx=0 --no-penalty

# 5) 항상 추론(Thinking) 기본 활성 + 4096t 소프트 컷
~/llm.sh start 524k --fitq2-unbound --thinking --thinking-budget=4096 --soft-cut
```

---

## 1. 프로필 & 모델 가중치

### 1.1 컨텍스트·풀 프로필 (`[524k | 1m | wide | 16k]`)

| 프로필 | `CONTEXT` / `POOL` | GPU 캐시 | 메모리 한도 (`LIMIT`/`RESERVE`) | 장점 | 단점 / 주의 | 추천 상황 |
| --- | --- | ---: | --- | --- | --- | --- |
| **`524k`** *(기본)* | `524K` / `1M` | `0.5 GiB` | `111G` / `7G` | `node0` 실가용 RAM 여유 최대(`~7.8 GiB`), 가장 보수적·안정적 | 3~4명이 동시에 300K+ 세션을 열면 풀 경합 발생 가능 | 1~2인 일상 코딩·에이전트 |
| **`wide`** | `524K` / **`2M`** | **`1.0 GiB`** | `113G` / `6G` | 4세션 × 512K 무경합 KV 풀 + 2배 큰 GPU 프리픽스 캐시 | `524k` 대비 호스트 여유 RAM 약 `~0.5~1.0 GiB` 감소 | **다중 세션·에이전트 다수 동시 실행 권장** |
| **`1m`** | **`1,046,528`** / **`2M`** | `0.5 GiB` | `113G` / `6G` | 단일 요청 최대 **~1M 토큰** 컨텍스트 지원 (`1M` RoPE 필요) | 호스트 여유 RAM 가장 적음(`~6.3~6.8 GiB`), 1M 풀 채울 시 프리필 시간 증가 | 초대형 레포/문서 통째 분석 |
| **`16k`** | `16K` / `16K` | — | 기본 | 텍스트 전용, 아레나 최소·빠른 스모크/개발 테스트 | 비전 비활성, 짧은 컨텍스트만 지원 | 개발·벤치·기능 확인용 |

### 1.2 모델 가중치 (`--fitq2 | --fitq2-unbound | --stock | --unbound | --fitq15 | --fitq15-unbound`)

| 옵션 | 모델 ID | 장점 | 단점 / 주의 |
| --- | --- | --- | --- |
| **`--fitq2`** (`--fitq2-stock`, ★ 권장) | `dsv41-fitq2-325` | **Pure FITQ 2.0 `3.25 bpw` + `fq2` MTP**: 전 레이어 Block-128 FITQ 2.0 (`108.25 GiB`/노드, `MemAvailable 4.3~4.6 GiB`), 120W `2,380` / 140W `2,504 tok/s` 프리필, `POOL=1M` + `1.0G` RAM/`64G` NVMe 프리픽스 캐시 | `fitq2-325` 번들 + [`FITQ2-3.25bpw-StrixFold`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold) 컴패니언 팩 필요 |
| **`--fitq2-unbound`** | `dsv41-fitq2-325-unbound` | **Pure FITQ 2.0 `3.25 bpw` Unbound v2**: `5.03 GiB`/노드 사이드카로 **속도 손실 0.0%, 추가 VRAM 0 MiB** 비검열 적용 | 양 노드 `$BUNDLE/sidecars/rank{0,1}of2-fitq2-325-unbound.bin` 필요 ([`UNCENSORED.md`](UNCENSORED.md)) |
| `--stock` | `dsv41-fitq` | 레거시 FITQ 1.0 (3.0 bpw) 원본 Stock (`fitq-1.0` 브랜치 호환) | 레거시 `fitq-1214` 번들 필요 |
| `--unbound` | `dsv41-fitq-unbound` | 레거시 FITQ 1.0 Unbound v2 (`4.25 GiB`/노드) | 레거시 `fitq-1214` 번들 + `unbound-v2-rank*.bin` 필요 |
| `--fitq15` / `--fitq15-unbound` | `dsv41-fitq15*` | 레거시 FITQ 1.5 Pro (`1.0+2.0` 혼합, `fitq-1.5` 브랜치 호환) | [`FITQ15-Pro`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ15-Pro) 사이드카 필요 |

---

## 2. 성능 · 커널 · 전력 제어 옵션

### 2.1 64K+ 롱컨텍스트 2-stage IU4 근사 인덱서 (`--index-approx`, `INDEX_APPROX`)

`n_comp >= 32,768`(컨텍스트 **64K 이상**) & `rows >= 64` 프롬프트 인코더(`L2, L8, L14`)에서만 작동하며, **64K 미만 프롬프트와 모든 디코드 스텝은 0-bit 완전 동일**합니다. 기존 128 MiB 스크래치 버퍼를 재사용하므로 **추가 VRAM은 0 B**입니다.

> **실측 기준**: 2 × Beelink GTR9 Pro, 120W, 40-layer teacher-forced KL + 150K/384K 실제 코드베이스 NIAH (`AMBER-QUARTZ-4917`).

| 옵션 (`--index-approx=...`) | 별칭 | 내부 동작 (Stage 1 IU4 → Stage 2 Exact BF16) | 150K / 414K 인덱서 (2K 청크) | 384K 콜드 프리필 | 150K 품질 (`p50 KL` / `Top-1` / `HC flip` / `NIAH`) | 장점 | 단점 / 주의 |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| **`3`** *(기본 ★)* | `on`, `default`, `fast`, `b2` | `B=2` 풀링 IU4 → 상위 `512×8` (`4K`) BF16 재평가 | `46.8 ms` / `~105 ms` (**2.2~2.5×**) | **`192.3s` (`2,045 tok/s`, +7.0%)** | `0.00010` / **`99.22%`** / **`0/237`** / **10/10** *(384K도 `0/108`, NIAH 10/10)* | **파레토 최적**: 384K까지 `2,000+ tok/s` 유지, 64t greedy `63/64` 일치, HC flip 0건 | 64K+ 구간에서 exact BF16 대비 0-bit 완전 일치는 아님 (근사 특성상 near-tie 토큰 변경 가능) |
| **`0`** | `off`, `exact`, `--no-index-approx` | 비활성 (전체 Exact BF16 `aux.index_rows_st`) | `103.2 ms` / `261.8 ms` (1.0×) | `205.8s` (`1,911 tok/s`) | `0` / `100%` / `0/237` / 10/10 | **0-bit 완전 정확**, 오라클·회귀 비교의 기준선 | 150K~414K에서 `O(L)` 인덱서 비용이 커져 테일 프리필 속도 하락 |
| **`1`** | `safe`, `hq`, `b1` | `B=1` 무풀링 IU4 → 상위 `512×8` (`4K`) | `77.6 ms` / `177.9 ms` (1.3~1.5×) | — | **`0.00009`** / **`100.00%`** / **`0/237`** / 10/10 | **최고 정밀 근사** (`150K Top-1 100%`), 보수적 안전망 | `Mode 3` 대비 속도 이득이 절반 수준 |
| **`2`** | `b2-8k` | `B=2` 풀링 IU4 → 상위 `1024×8` (`8K`) | `57.1 ms` / `110.4 ms` (1.8~2.4×) | — | `0.00013` / `99.22%` / **`0/237`** / 10/10 | `Mode 3`보다 Stage 2 후보가 2배 넓음 | `Mode 3`보다 Stage 2가 ~10 ms 느리고 150K 실측 품질 차이는 미미 |
| **`4`** | `max`, `b4` | `B=4` 풀링 IU4 → 상위 `1024×8` (`8K`) | `44.9 ms` / `~74 ms` (**2.3~3.5×**) | — | `0.00011` / `98.44%` / `1/237` / 10/10 | 400K+ 초장문에서 가장 빠름 | **품질 절벽 시작점**: 첫 HC flip(`1/237`) 발생 및 `max KL` 2배 상승 |
| **`5`** | `hybrid` | `L2`: `B=1→4K`, `L8/L14`: `B=2→8K` | `~64 ms` / `~133 ms` | — | *(실험용)* | 민감한 `L2`만 무풀링 유지 | `Mode 3` 대비 실익 적음 |

- **캐시 안전성**: `INDEX_APPROX` 값은 `planText`(`idx_approx=M`)에 포함되어 랭크 간 핸드셰이크 일치 검증 및 `sf-disk` 프리픽스 캐시 네임스페이스 자동 분리에 쓰입니다. 모드를 바꿔 기동해도 기존 캐시와 섞이지 않습니다(전환 직후 첫 턴만 콜드 프리필).

### 2.2 전력/팬 동적 제어 (`--thermal`, Beelink GTR9 Pro 전용)

> 타 제조사 보드에서는 안전을 위해 실행이 자동 거부됩니다([`tools/thermal/README.md`](../tools/thermal/README.md)).

| 옵션 (`--thermal=...`) | 별칭 | 전력(PPT) / 팬 동작 | 장점 | 단점 / 주의 |
| --- | --- | --- | --- | --- |
| **`off`** *(기본)* | `--thermal-off`, `--quiet` | `120W` 고정 + BIOS 기본 팬 | 가장 정숙하고 저전력·저발열 | 지속 풀부하 시 순정 팬 기울기(`+1 PWM/°C`)가 완만해 `80~84°C`까지 상승할 수 있음 |
| **`balanced-120w`** *(★ 저소음 냉각 추천)* | `--balanced`, `--balanced-120w` | 유휴 `120W` BIOS 정숙 ↔ 부하 시 `120W` + 저소음 선형 팬 (`~2,200~2,500 RPM`) | **순정 수준의 정숙함으로 풀부하 온도 `59~69°C` 안정 유지**, 유휴 시 즉시 순정 복귀 | 140W 부스트는 미사용 |
| **`boost-140w`** | `--thermal=on`, `--boost-140w` | 유휴 `120W` 정숙 ↔ 부하 시 `140W` + 능동 팬 | **프리필 +4.4% ~ +5.2% 가속** (`2,504 tok/s`, 120W 클럭 하락 완화) | 부하 중 소비전력(+20W/노드)·팬 소음 증가 |
| **`summer-120w`** | `--summer` | `120W` 유지 + 고온 시 강력 팬 | 여름철 고온 환경에서 온도 안정화 | 부하 중 팬 소음 증가 |
| **`summer-140w`** | `--summer-boost` | 부하 시 `140W` + 강력 팬 | 고온 환경에서도 최대 프리필 성능 유지 | 전력·소음 최대 |

### 2.3 `serve.conf` 핵심 엔진 최적화 옵션 (고급)

| `serve.conf` 키 (환경변수) | 기본값 | 역할 | 장점 | 단점 / 주의 |
| --- | :---: | --- | --- | --- |
| `DECODE_DIRECT` (`TF_DS_DECODE_DIRECT`) | `1` | 디코드·드래프터 RDMA Gather에 `direct_bufs` 제로카피 재사용 | 디코드 지연 감소, **0-bit 완전 동일** | 비활성(`0`) 시 디코드 소폭 느려짐 (진단용) |
| `MOE_PREFILL_BF16` (`TF_DS_MOE_PREFILL_BF16`) | `1` | FITQ MoE 프리필 `down_out`을 BF16 저장 후 FP32 누산 | **스크래치 VRAM -125.8 MiB/노드**, 150K 프리필 ~3% 단축, 디코드 FP32 0-bit 유지 | 프리필 단계에서 FP32 대비 극미세 BF16 반올림(KL `~1e-5` 수준) |
| `PREFILL_CHUNK` (`--prefill-chunk=8192\|4096\|2048`) | RDMA `8192` / TCP `2048` | 프리필 청크 크기 (`8192` = `2×4096` split-zip, `COLL_SLOT_KIB=4352` + `COLL_DIRECT_KIB=163840` 자동 페어) | `8192` + Pack A–D에서 장문 프리필 `2,212~2,352 tok/s` (**120W로 기존 140W 상회**) | `8192` 시 새치기 최대 대기 `~1.8s → ~3.5~4.6s` 및 아레나 `+1.35 GiB`/노드 (다중세션 즉각 새치기 우선 시 `--chunk-4k`) |
| `COLL_DIRECT_KIB` (`TF_COLL_DIRECT_KIB`) | RDMA `163840` (`8K`) / `81920` (`4K`/`2K`) | Zero-copy 직접 RDMA gather 버퍼 크기 (4개 버퍼 + `16/5` Engram direct) | `COLL_SLOT_KIB=4352` 콤팩트 슬랩으로 슬랩 RAM `-730 MiB` 절감하면서 8K 제로카피 RDMA 유지 | `llm.sh`가 `--prefill-chunk`에 맞춰 자동 설정 (수동 수정 불필요) |
| `PREFILL_SPLIT` / `PREFILL_SPLIT_LARGE` | `256` / `1` | 청크를 두 반쪽으로 나눠 연산과 RDMA 통신을 레이어 단위로 중첩 | 프리필 **+34%**, 0-bit 동일 | 랭크당 아레나 `+0.62~0.68 GiB` 사용 |
| `DRAFTS` (`--no-drafts`) | `1` | DSpark 투기적 디코딩(MTP) | 코드/산문 디코드 **1.5× ~ 2.4× 가속**, **AR과 0-bit 동일** | `0`으로 끄면 순수 AR(~35 tok/s)로 하락 (벤치/디버그 외 끌 이유 없음) |
| `DRAFT_BYPASS_AT` | `6` | 동시 활성 스트림 N개 이상에서 자동으로 드래프팅 우회 | 6~8동시성에서 총 처리량 증가 | 4스트림 프로필(`STREAMS=4`)에서는 자동 비활성 |
| `HC_INLINE` | `1` | HyperConn 디코드 믹스 커널 인라인 합체 (4런치 → 2런치) | 디코드 런치 오버헤드 절감, 0-bit 동일 | `HC_SIDE=1`과 동시 사용 불가 |
| `L2_PREFETCH` | `1` | 디코드 가중치 MALL(32 MB) 사전 프리페치 | 디코드 대역폭 효율 개선 | `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1` 의존 |
| `ENGRAM_AIO` / `ENGRAM_PIN_SCALES` / `ENGRAM_ROW_CACHE_MIB_R0,R1` | `1` / `1` / `512, 1536` | Engram `O_DIRECT` 비동기 I/O, 스케일 RAM 고정, 랭크별 비대칭 LRU 행 캐시 | NVMe IOPS 절반 이하, 디코드 중 I/O 병목 제거 | 호스트 RAM 약 `~1.25 GiB`(R0) / `~2.25 GiB`(R1) 사용 (OOM 가드 자동 조절) |

---

## 3. 추론(Thinking) · 반복 루프 방지 옵션

| CLI 플래그 (`llm.sh start`) | `serve.conf` 키 | 기본값 | 장점 | 단점 / 주의 |
| --- | --- | :---: | --- | --- |
| `--thinking` / `--no-thinking` | `THINKING` | `0` (OFF) | OFF 기본값은 일반 채팅·에이전트 응답이 즉각적이고 토큰 절약. 요청에서 `reasoning_effort` 지정 시 자동 추론 활성 | `--thinking` ON 시 모든 미지정 요청도 사고 블록을 생성해 첫 답변 지연·토큰 소비 증가 |
| `--thinking-budget=N` | `THINKING_BUDGET` | `0` (요청별/무제한) | 장문 추론 폭주·과도한 지연 상한 설정 가능 (예: `4096`) | 너무 작게 잡으면 복잡한 코딩/수학 문제에서 추론이 중간에 끊길 수 있음 |
| `--thinking-budget-mode=soft\|hard` (`--soft-cut` / `--hard-cut`) | `THINKING_BUDGET_MODE` | `soft` | **`soft`**: 예산 직전 줄바꿈에서 마무리 힌트를 주입해 자연스럽게 `</think>` 종료(미종료 시 hard 폴백) | `hard`는 정확히 예산 토큰에서 즉시 절단하므로 문맥이 어색할 수 있음 |
| `--thinking-budget-auto` / `--no-thinking-budget-auto` | `THINKING_BUDGET_AUTO` | `1` (ON) | `max_tokens >= 256`일 때 `min(max_tokens/4, 2048)` 답변 여유를 자동 확보해 사고만으로 출력이 끝나는 사고 방지 | `max_tokens` 전부를 사고에만 쓰고 싶을 때는 `--no-thinking-budget-auto` 필요 |
| `--freq-penalty=X` (`-2.0 ~ 2.0`) | `FREQUENCY_PENALTY` | **`0.15`** | 최근 윈도우 내 반복 토큰 감점으로 장문·코딩 에이전트 무한 반복 루프 대폭 억제 | 정확한 코드/JSON/표 반복 출력이 아주 드물게 변형될 수 있음 (완전 무변형 필요 시 `--no-penalty`) |
| `--pres-penalty=X` (`-2.0 ~ 2.0`) | `PRESENCE_PENALTY` | `0` | 이미 등장한 토큰에 균일 감점을 주어 주제 다양성 유도 | 코딩·기술 문서에서는 변수명/키워드 재사용을 방해할 수 있음 |
| `--rep-penalty=X` (`(0, 10]`) | `REPETITION_PENALTY` | `1.0` (OFF) | 승수형 반복 억제 (`> 1.0`) | `freq-penalty`와 중첩 시 과도한 억제 위험 → 기본 `1.0` 유지 권장 |
| `--penalty-window=N` (`0..4096`) | `PENALTY_WINDOW` | `128` | 최근 `128`토큰 슬라이딩 윈도우만 검사해 장문 전반의 어휘 다양성 훼손 없이 국소 루프만 차단 | 윈도우가 너무 크면 긴 코드에서 정상 반복도 감점됨 |
| `--no-penalty` | 위 3종 초기화 | — | 모든 샘플링 패널티 해제 (`freq=0, pres=0, rep=1.0`), 벤치·정확 재현에 유리 | 장문·저온도 생성 시 반복 루프 가능성 소폭 증가 (`LOOP_GUARD=1`은 계속 안전망 역할) |
| *(항상 활성)* | `LOOP_GUARD` | `1` | 사고 128t / 답변 192t 주기 반복 감지 시 안전 종료 | 비정상 폭주만 차단하므로 정상 출력 영향 거의 없음 |

> 에이전트용 샘플링 권장값(`TEMPERATURE=0.6`, `TOP_K_MAX=56`, `SEED_RANDOM=1`, `DRAFT_TEMPERATURE=1.0`)의 상세 배경은 [`docs/AGENTS.md`](AGENTS.md) 및 [`docs/DEEPSEEK-1214.md`](DEEPSEEK-1214.md)를 참고하세요.

---

## 4. 동시성 · 새치기(Cut-In) · 요청 본문 크기

| CLI 플래그 (`llm.sh start`) | `serve.conf` 키 | 기본값 | 장점 | 단점 / 주의 |
| --- | --- | :---: | --- | --- |
| `--cut-in=on\|off\|토큰수` / `--no-cut-in` | `FILL_CUT_IN` + `FILL_SLICE_MS=1000` | `on` (`8192t`) | **인터럽트 방식**: 단독 요청 시 오버헤드 **0%**. 장문 프리필(예: 100K+) 도중 짧은 요청(`<=8192` 신규 토큰)이 들어오면 현재 청크 직후 양보해 **TTFT ~2초**로 즉시 응답 | 장문 프리필 도중 짧은 요청이 끼어들면 장문 쪽 완료 시간이 짧은 요청 프리필만큼 약간 늘어남 |
| `--body-mib=N` (`1..1024`) | `HTTP_BODY_LIMIT_MIB` | **`512`** (`MiB`) | 다중 윈도우 비전 세션(수백 장 base64 이미지)·초장문 에이전트 JSON 요청도 `413` 없이 수용 (사전 할당 없음) | 매우 큰 중복 요청이 동시에 몰릴 경우 호스트 RAM 사용 증가 (`32` 또는 `128`로 낮추면 보수적 제한) |
| *(설정 파일)* | `QUEUE_MAX` / `QUEUE_MIB` | `64` / `4096 MiB` | 대기열 상한 초과 시 `HTTP 429` + `Retry-After`로 OOM 방지 | 동시 폭주 환경에서만 조정 필요 |

---

## 5. 비전(이미지) 옵션 (`524k`, `1m`, `wide` 프로필)

> **다중 윈도우 `img_buf` 스트리밍 & `pi agent` 설정 가이드**: 누적 이미지 토큰이 `img_buf`(`128K`)를 초과해도 추가 VRAM 없이 자동 스트리밍하며, KV 캐시 적중 시 과거 이미지를 완전 스킵합니다. 상세 아키텍처와 `pi agent` 권장 설정(`compaction.reserveTokens: 49152`, FIFO 퇴출 방지)은 **[`docs/VISION-STREAMING-AND-PI-AGENT.md`](VISION-STREAMING-AND-PI-AGENT.md)**를 참고하세요.

| CLI 플래그 (`llm.sh start`) | `serve.conf` 키 | 기본값 | 장점 | 단점 / 주의 |
| --- | --- | :---: | --- | --- |
| `--image-tokens=64k\|96k\|128k\|N` | `MAX_IMAGE_TOKENS` | **`128k`** (`131,072`) | 랭크당 `img_buf` 스트리밍 윈도우 크기 (`128K` 초과 요청도 다중 윈도우로 자동 스트리밍, 컨텍스트 한도 내 무제한) | 시작 시 랭크당 `N × 10 KiB` GPU 메모리 고정 예약 (`128K ≈ 1,280 MiB`, `96K ≈ 960 MiB`, `64K ≈ 640 MiB`) |
| `--max-pixels=128m\|256m\|512m\|1g\|2g\|4g` | `MAX_IMAGE_PIXELS` | **`4g`** (`4,096 Mi`) | 수백 장 FHD/4K 멀티턴 세션에서도 누적 픽셀 거절 방지 (단일 이미지 DOS 가드 `128 Mi`는 항상 유지) | 콜드 리플레이 시 다수 이미지 디코딩은 인코더 스레드에서 순차 처리 (`IMAGE_MEMO`로 반복 턴 재디코딩 0) |
| *(프로필 자동)* | `MAX_IMAGES` | **`1024`** | 멀티턴에서 과거 이미지를 퇴출하지 않고 유지해 **98~99% KV 프리픽스 캐시 적중** 유지 | 클라이언트에서 64장 FIFO 퇴출 시 KV가 매 턴 깨지므로 비활성/상향 권장 |
| *(자동 적용)* | `IMAGE_MEMO` / `IMAGE_ROWS_CACHE_MIB` / `IMAGE_ROWS_BUDGET_MIB` | `4096` / `512 MiB` / `1408 MiB` | 반복 턴 이미지 재디코딩·ViT 재실행 완전 스킵 + 슬라이딩 윈도우 `releaseBefore`로 콜드 리플레이 시에도 호스트 RAM 상한 유지 | `node0` 호스트 RAM에 최대 `512 MiB` 캐시 점유 |
| *(자동 적용)* | `FILL_IMAGES` | `1` | 이미지 포함 장문 프롬프트도 `FILL_SLICE_MS` 슬라이스·새치기 대상에 포함 (다중 윈도우 중 `AsideSpans`·`images_streaming` 호환) | 비활성 시 이미지 프롬프트가 끝날 때까지 다른 채팅이 대기 |

---

## 6. 프리픽스 캐시 & 전송 계층 (자동 감지)

- **GPU + 디스크 2단계 프리픽스 캐시 (`PROMPT_CACHE_GIB`, `PROMPT_DISK_GIB=64`)**:
  - 재시작 후에도 `8,192`토큰 이상 프롬프트 상태를 NVMe(`~/strixfold-cache/prefix`)에서 복원해 `Warm KV-Hit TTFT ~0.5~1.2초` 달성.
  - 배포 커밋, 킷 해시, `WEIGHT_OVERRIDE`, `MOE_PREFILL_BF16`, **`INDEX_APPROX`** 등이 모두 네임스페이스 키에 포함되므로 설정 변경 시 캐시가 오염되지 않습니다.
- **USB4 전송 자동 감지 (`llm.sh`)**:
  - `/sys/class/infiniband/usb4_rdma*`가 감지되면 **80G USB4-over-RDMA**(`PREFILL_CHUNK=4096`, `COLL_SLOT_KIB=51264`, `RDMA_GID=1`)로 자동 설정되며, 없으면 **Dual USB4 TCP**(`PREFILL_CHUNK=2048`, `COLL_PROXY_STRIPE_KIB=16`)로 자동 폴백합니다.

---

## 7. `~/llm.sh` 전체 서브커맨드 한눈에 보기

| 명령어 | 설명 |
| --- | --- |
| `~/llm.sh` | 대화형 제어판 (프로필·가중치·전력/팬·64K+ 인덱서·새치기·본문·Thinking·이미지 상한을 번호로 선택) |
| `~/llm.sh start [프로필] [옵션...]` | 2노드 클러스터 기동 (USB4 40G×2 · OOM · H2H 사전 검증 포함) |
| `~/llm.sh stop` | 안전 종료 + 전력/팬 120W 기본 정숙 복원 |
| `~/llm.sh status` | 활성 프로필(`IDX_APX`, `THINKING`, `PEN`, `CUT_IN` 등), USB4/RDMA 링크, 실가용 RAM/GTT, 온도/팬 일괄 조회 |
| `~/llm.sh test` | 무인증 401 차단 + `/v1/models` + HTTPS 실시간 스트리밍 응답 검증 |
| `~/llm.sh info` / `models-json` | LAN HTTP/HTTPS URL, API Key, `pi agent`용 `models.json` 출력 |
| `~/llm.sh thermal [off\|balanced-120w\|boost-140w\|summer-120w\|summer-140w\|status]` | 서버 재시작 없이 GTR9 Pro 전력/팬 모드 실시간 전환 |
| `~/llm.sh dashboard [start\|stop\|restart\|status]` | 2노드 실시간 웹 모니터링 대시보드(`:8899`) 제어 |
| `~/llm.sh ip [wired\|lan\|<IP>\|status]` | `node0` 유선 단독(`10.42.0.1`) ↔ LAN IP 전환 및 TLS 인증서 자동 재발급 |
| `~/llm.sh poweroff \| reboot [-y]` | `sf-disk` 플러시 후 양 노드 동시 안전 종료/재부팅 |
