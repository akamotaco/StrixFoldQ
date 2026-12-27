# 멀티턴 비전 윈도우 스트리밍 & `pi agent` 권장 설정 가이드

StrixFold(HIP TP=2)에서 **수백 장의 이미지가 누적되는 장문 멀티턴 비전 세션**을 **추가 VRAM `0 MiB`** 및 **98~99% KV 프리픽스 캐시 적중** 상태로 처리하는 아키텍처와, **`pi agent` 클라이언트 최적화 설정**(컨텍스트 컴팩션 데드존 해소 + 이미지 FIFO 퇴출 방지)을 정리한 문서입니다.

---

## 1. 배경: 비전 토큰과 KV 캐시는 어떻게 동작하는가?

DeepSeek-V4.1-Flash에서 이미지(비전) 토큰은 **KV 캐시 계층에서 텍스트 토큰과 완전히 동일하게 취급**됩니다.

1. **프리필 시점(최초 1회)**:
   - Rank 0의 ViT(32L, W8A8)가 이미지를 최대 `1,024`개의 임베딩 행(`bf16 [tokens, 5120]`, `10 KiB/토큰`)으로 변환합니다.
   - 이 임베딩 행은 양 노드의 고정 GPU 스테이징 버퍼 **`img_buf`**에 올라가 Layer 0 입력으로 주입되며, 40개 레이어를 통과해 압축 FP4 MLA KV 캐시(`890 B/토큰`) 및 `sf-disk` NVMe 프리픽스 블록에 기록됩니다.
   - 프롬프트 캐시 키는 각 이미지의 BLAKE3-256 다이제스트로부터 생성된 고유 토큰 ID 시퀀스(`imageKeyId`)로 치환되어 저장됩니다([`prompt_cache.zig`](../zig/src/core/prompt_cache.zig)).
2. **이후 턴(KV 캐시 히트)**:
   - 앞선 턴의 이미지가 **동일한 위치·내용 그대로 유지**되면, KV 캐시가 해당 구간을 통째로 재사용합니다.
   - `encoder.zig`는 `img.at + img.tokens <= resume_start`인 이미지를 **완전히 스킵**(`ViT 인코딩 0회`, `img_buf 전송 0 B`, `0 ms`)합니다.

### 왜 기존에는 새 이미지가 들어올 때마다 125초 풀 프리필이 발생했는가?

기존 구성에는 두 가지 병목이 맞물려 있었습니다.

1. **클라이언트 측 FIFO 이미지 퇴출 (`64장` 상한)**:
   - `pi agent` 등 클라이언트에서 메모리/서버 한도 회피용으로 대화 히스토리의 이미지를 최근 `64장`만 남기고 **가장 오래된 이미지(#1)를 삭제(FIFO)**하면, 프롬프트 앞부분(예: 토큰 ~`6,144` 위치)의 토큰 시퀀스가 바뀝니다.
   - 그 결과 기존에 `294,912`토큰까지 적중하던 KV 프리픽스 캐시가 `6,144`토큰까지 붕괴해, 매 이미지 턴마다 ~290K 토큰을 처음부터 다시 프리필(`~125초`)하게 됩니다.
2. **서버 측 단일 `img_buf` 누적 상한**:
   - 기존 엔진은 요청 내 **모든 누적 이미지 토큰 합계**가 `img_buf` 크기(`MAX_IMAGE_TOKENS`, 기존 `96K`→`128K`)를 넘으면 KV 캐시에 이미 들어간 과거 이미지까지 합산해 즉시 거절(`TooManyImageRows` / `vision.max_tokens`)했습니다.

---

## 2. 근본 해결: 다중 윈도우 `img_buf` 스트리밍 (커밋 `f82262000`)

`img_buf` VRAM을 늘리지 않고(**`128K` = `1,280 MiB/노드` 고정, 추가 VRAM `0 MiB`**) 컨텍스트 윈도우(`524K` / `1M`) 안에서 **누적 이미지 수와 토큰을 사실상 무제한으로 유지**할 수 있도록 엔진을 개편했습니다.

### 2.1 핵심 구현 구조

| 계층 | 파일 | 변경 내용 |
| --- | --- | --- |
| **윈도우 분할** | [`fill_spans.zig`](../zig/src/families/dsv41/fill_spans.zig) | `firstPastResume()` · `windowSpans()`: `resume start` 이후 실제로 필요한 이미지만 `img_buf` 크기(`cap`) 단위로 순차 윈도우 패킹. 단일 이미지가 `cap`을 넘을 때만 `TooManyImageRows` 반환 |
| **청크 간 순환 스트리밍** | [`lanes.zig`](../zig/src/families/dsv41/lanes.zig) | `loadImageWindow()` · `ensureImageWindow()`: `fillStart`에서 Window 0을 적재하고, `fillChunks`가 다음 윈도우의 이미지 경계에 도달하면 기존 `.fill_images` 프레임(Rank 1 프로토콜 무변경, `prepareImages`의 `m.stream.synchronize()`로 안전한 덮어쓰기 보장)으로 Window 1, 2…를 스트리밍. 경계 이미지가 청크에 걸치면 새 윈도우에 포함해 0-bit 동일성 유지, `AsideSpans`로 `FILL_CUT_IN` 새치기 일시정지/재개도 완벽 호환 |
| **슬라이딩 윈도우 인코더** | [`encoder.zig`](../zig/src/families/dsv41/encoder.zig), [`encoder_gate.zig`](../zig/src/families/dsv41/encoder_gate.zig), [`rows_cache.zig`](../zig/src/families/dsv41/rows_cache.zig) | 단일 거대 `j.rows` 버퍼를 이미지별 `Pic.rows`로 전환. `e.cap` 한도 도달 시 `paused_window` 상태로 대기(`ready() == true` 반환해 다중 스트림에서도 데드락 없음)하고, 프리필 청크가 지나친 이미지를 `releaseBefore(pos)`로 즉시 해제해 다음 윈도우를 백그라운드 인코딩. `TOWER_SLICE_MS` 홀드 중 대기 시 `rushFor()`로 데드락 방지 |
| **스트리밍 수명 관리** | [`stream.zig`](../zig/src/core/lanes/stream.zig), [`lane_host.zig`](../zig/src/core/lane_host.zig) | `Stream.images_streaming` 플래그를 두어 `FILL_IMAGES=1` 슬라이스 일시정지 시 남은 윈도우가 있으면 인코더 잡을 조기 `forget`하지 않고 유지 |
| **서버·런처 기본값** | [`native.zig`](../zig/src/families/dsv41/native.zig), [`llm.sh`](../tools/dsv41-hip/llm.sh), [`serve.conf`](../tools/dsv41-hip/serve.conf) | HIP에서 `vision.max_tokens = 0`(누적 토큰 거절 해제, 전체 프롬프트는 `context_window`로 보호). 기본값 상향: `MAX_IMAGE_TOKENS=131072` (`img_buf` 128K 윈도우), `MAX_IMAGES=1024`, `MAX_IMAGE_PIXELS=4294967296` (4G px, 단일 이미지 128M px 폭탄 방어 유지), `HTTP_BODY_LIMIT_MIB=512`, `IMAGE_ROWS_BUDGET_MIB=1408` |

### 2.2 두 가지 케이스의 동작

- **Case A — 멀티턴 KV 캐시 히트 (실사용 99%)**:
  - 과거 이미지 100~500장이 히스토리에 그대로 남아 있어도 `resume` 지점 이전 이미지는 `skipped` 처리됩니다.
  - 신규 이미지 1장만 ViT 인코딩 + 델타 프리필을 수행해 **TTFT ~1~3초**로 즉시 응답합니다.
- **Case B — 서버 재시작 / 캐시 미스 시 `>128K` 이미지 토큰 콜드 리플레이**:
  - 140장 이상(`>131,072` 이미지 토큰)이 한 번에 `start=0`부터 들어와도 에러나 OOM 없이 `img_buf`(`128K`)와 인코더 호스트 RAM(`<= 1,280 MiB`)을 순환 재사용하며 끝까지 프리필합니다.

### 2.3 실측 검증 결과 (2 × Strix Halo TP=2, `deploy f822620002a6`)

`fitq15-unbound` · `wide` (`524K ctx / 2M pool`, `MAX_IMAGE_TOKENS=131072`) 실서버에서 `1400×1400` 고유 PNG 140장(`139,337` 토큰 > `131,072` `img_buf` 128K 캡)으로 3턴 연속 검증:

| 턴 | 입력 조건 | `cached_tokens` (KV 적중률) | Rank 0 인코더 로그 | 소요 시간 / 정확도 |
| --- | --- | ---: | --- | --- |
| **Turn 1 (Cold)** | 140장 (`139,337t` → **Window 0 + Window 1** 2회 스트리밍) | `0` (`0%`) | `pictures=140 encoded=124 cached=16 skipped=0` | `136.88s` · Window 0(`Red`)·Window 1(`Blue`) 모두 정확 인식 |
| **Turn 2 (+1장)** | 누적 141장 (`140,369t`, 기존 140장 유지) | **`137,216` (`97.8%`)** | `pictures=141 encoded=1 cached=3 skipped=137 ms=662` | **`2.79s`** · 신규 이미지(`Green`) 정확 인식 |
| **Turn 3 (텍스트)** | 누적 141장 (`140,394t`, 텍스트 질문만 추가) | **`139,264` (`99.2%`)** | `pictures=141 encoded=0 cached=2 skipped=139 ms=4` | **`1.15s`** · 3색(`Red, blue, green`) 정확 회상 |

- 양 노드 여유 RAM `5.7~6.3 GiB` 안정 유지, 오류 `0`건.

---

## 3. `pi agent` 권장 설정 가이드

StrixFold `524K` 비전 서버와 함께 `pi agent`를 장시간 운용할 때 필요한 **3가지 핵심 설정**입니다.

### 3.1 컴팩션 데드존(Context Overflow) 방지 — `~/.pi/agent/settings.json`

#### 증상
세션이 길어져 프롬프트가 `~491K–507K` 구간에 도달하면 `pi agent` 자동 컴팩션이 발동하기 전에 서버가 아래 오류를 반환합니다.

```text
Error: This server's maximum context length is 524270 tokens, but the rendered prompt has 494291
tokens and requests 32768 reply tokens, which exceeds the context window. Reduce the prompt to at
most 491502 prompt tokens or request at most 29979 reply tokens, including chat template and
thinking tokens.
```

#### 원인
- 서버의 `usableContext(524288, round_rows=16) = 524,270` 토큰이며, `pi agent`는 요청 시 `max_tokens: 32,768`을 함께 보냅니다.
  - 서버 허용 최대 프롬프트: `524,270 - 32,768 = 491,502` 토큰
- 반면 `pi agent` 기본 `compaction.reserveTokens`는 **`16,384`**이므로 자동 컴팩션 임계치가 `524,270 - 16,384 = 507,886` 토큰에 걸립니다.
- 그 사이 **`491,502 ~ 507,886` (약 16.4K 토큰) 데드존**에서는 컴팩션이 발동하지 않은 채 요청이 전송되어 매번 `400` 에러가 납니다.

#### 해결 (`~/.pi/agent/settings.json`)
`compaction.reserveTokens`를 `max_tokens(32,768)` + 안전 여유(채팅 템플릿·도구 스키마·이미지 토큰 추정 오차 `16,384`) 합계인 **`49152`** (`48K`)로 설정합니다. (프롬프트 `~475K` 도달 시 자동 컴팩션 발동)

```json
{
  "compaction": {
    "reserveTokens": 49152
  }
}
```

> `maxTokens`를 `65536` 전부 요청하는 클라이언트라면 `reserveTokens`를 `81920` (`65536 + 16384`) 이상으로 잡으세요.

### 3.2 모델 공급자 설정 — `~/.pi/agent/models.json`

`~/llm.sh models-json`으로 자동 생성할 수 있으며, 핵심 항목은 아래와 같습니다(`contextWindow`는 `524288`이 아니라 `usableContext`인 **`524270`**으로 맞춥니다).

```json
{
  "providers": {
    "strixfold": {
      "baseUrl": "http://<NODE0_LAN_IP>:8080/v1",
      "api": "openai-completions",
      "apiKey": "<YOUR_API_KEY>",
      "models": [
        {
          "id": "dsv41-fitq15-unbound",
          "name": "DeepSeek-V4.1-Flash 1214 FITQ 1.5 Pro Unbound (524K, Vision)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 524270,
          "maxTokens": 65536,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          },
          "compat": {
            "supportsStore": false,
            "supportsDeveloperRole": true,
            "supportsReasoningEffort": true,
            "supportsUsageInStreaming": true,
            "maxTokensField": "max_tokens",
            "thinkingFormat": "deepseek",
            "thinkingTokenBudgetField": "thinking_budget"
          },
          "thinkingLevelMap": {
            "minimal": null,
            "medium": null,
            "xhigh": null,
            "low": "low",
            "high": "high",
            "max": "max"
          }
        }
      ]
    }
  }
}
```

> `id`는 실행 중인 서버 모델(`dsv41-fitq`, `dsv41-fitq-unbound`, `dsv41-fitq15`, `dsv41-fitq15-unbound`)에 맞춰 지정합니다(`~/llm.sh info`에서 확인 가능).

### 3.3 이미지 히스토리 제한(FIFO 슬라이딩 윈도우) 해제 권장

- **하지 말아야 할 설정**: 최근 `N`장(예: 64장)만 남기고 **가장 오래된 이미지를 매 턴 삭제하는 FIFO 슬라이딩 윈도우**.
  - `N`장에 도달하는 순간부터 새 이미지가 1장 들어올 때마다 앞선 이미지가 제거되어 KV 프리픽스가 첫 이미지 위치까지 붕괴 → 매 이미지 턴마다 풀 프리필 반복.
- **권장 설정**:
  - 클라이언트 측 이미지 개수 제한을 **해제하거나 `512`~`1024`장 이상**으로 충분히 크게 설정합니다(StrixFold 기본값: `MAX_IMAGES=1024`, `MAX_IMAGE_PIXELS=4G`, `HTTP_BODY_LIMIT_MIB=512`, `img_buf` 다중 윈도우 스트리밍).
  - 히스토리 정리는 개별 이미지 퇴출이 아니라 **컨텍스트 한계 도달 시 `compaction`(`reserveTokens: 49152`)으로 한 번에 요약 정리**하도록 맡기면, 컴팩션 전까지 모든 이미지/텍스트 턴이 **98~99% KV 캐시 히트(1~3초 응답)**를 유지합니다.
