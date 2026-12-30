#!/usr/bin/env bash
# llm.sh — 초보자용 StrixFold 2노드 클러스터 원클릭 제어 스크립트 (DeepSeek-V4.1-Flash / Mistral 5 Flash)
#
# 사용법:
#   ~/llm.sh                                                                                    (대화형 제어판 — DeepSeek / Mistral 5 Flash 양자 택일)
#   ~/llm.sh start [deepseek] [524k|1m|wide|16k] [--fitq2|--fitq2-unbound|--fitq15|--fitq15-unbound|--fitq10|--fitq10-unbound] [--prefill-chunk=8192|4096|2048] [--thermal=MODE] [...] (DeepSeek-V4.1-Flash Pure FITQ 2.0 / 1.5 / 1.0, StrixFold)
#   ~/llm.sh start mistral5 [--orig|--ablit] [--mtp|--no-mtp|--draft-k=N] [--spec-ngram] [--draft-nvfp4] [--ctx=32k|64k|131k] [--slots=1|2|4] [--chunk=512|1024] [--rdma|--tcp] [--temp=X] [--thinking-budget=N] [--reserve-answer=N] [--thermal=MODE]  (Mistral 5 Flash 422B FITQ 2.0 TP=2, WarpGrid)
#   ~/llm.sh start [stock|unbound] [524k|1m|wide|16k]                                           (기존 순서도 호환)
#   ~/llm.sh stop                                                   (안전 종료 — 실행 중인 DeepSeek/Mistral5 자동 감지)
#   ~/llm.sh status                                                 (USB4 · 메모리 · GPU · HTTPS · 전력/팬 상태)
#   ~/llm.sh test                                                   (HTTPS + API Key + 실시간 스트리밍 응답 테스트)
#   ~/llm.sh info                                                   (접속 URL, API Key, CA 인증서, pi models.json 안내)
#   ~/llm.sh models-json [--deepseek|--mistral5] [--https] [--text-only] [--ip=192.x.x.x]  (pi agent용 models.json 출력)
#   ~/llm.sh ip [wired|lan|<IP>|status]                             (node0 IP / 유선 Standalone 전환)
#   ~/llm.sh thermal [off|boost-140w|summer-120w|summer-140w|status](GTR9 Pro 전용 전력/팬 동적 제어)
#   ~/llm.sh dashboard [start|stop|restart|status|logs]             (실시간 웹 모니터링 대시보드 :8899)
#   ~/llm.sh poweroff | reboot [-y]                                 (양쪽 노드 동시 안전 종료 / 재부팅)
set -euo pipefail

NODE0_SSH="node0-lan"
STATE_DIR="${HOME}/.config/strixfold"
NODE0_IP_FILE="${STATE_DIR}/node0_ip"
SCRIPT_REAL_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# shellcheck source=usb4_lib.sh
source "${SCRIPT_REAL_DIR}/usb4_lib.sh"
SET_NODE0_IP_SCRIPT="${SCRIPT_REAL_DIR}/set_node0_ip.sh"
CLUSTER_POWER_SCRIPT="${SCRIPT_REAL_DIR}/cluster_power.sh"
THERMAL_CTL_SCRIPT="${SCRIPT_REAL_DIR}/../thermal/thermal_ctl.sh"
DASHBOARD_CTL_SCRIPT="${SCRIPT_REAL_DIR}/../monitor/dashboard_ctl.sh"
HTTP_PORT="8080"
HTTPS_PORT="8443"
# 파레토 최적 기본값: 인터럽트 방식(단독 시 오버헤드 0%) · 8192 신규토큰(~3초 이하) 새치기 · 1000ms 교대 슬라이스 · 10초 RDMA 타임아웃
DEFAULT_CUT_IN_TOKENS="8192"
DEFAULT_CUT_IN_SLICE_MS="1000"
DEFAULT_COLL_PROGRESS_MS="10000"
DEFAULT_BODY_LIMIT_MIB="512"
DEFAULT_THINKING="0"
DEFAULT_THINKING_BUDGET="0"
DEFAULT_THINKING_BUDGET_MODE="soft"
DEFAULT_THINKING_BUDGET_AUTO="1"
# 장문·추론 반복 루프 방지 기본값: 최근 128토큰 슬라이딩 윈도우 완만 frequency_penalty=0.15 + 2단계 LoopGuard(사고 128t/답변 192t)
DEFAULT_FREQUENCY_PENALTY="0.15"
DEFAULT_PRESENCE_PENALTY="0"
DEFAULT_REPETITION_PENALTY="1.0"
DEFAULT_PENALTY_WINDOW="128"
# 비전 윈도우 스트리밍·동시성 안전 기본값: 반복 턴 이미지 재디코딩 방지(IMAGE_MEMO=4096 ≈ 400 KiB) + 인코더 RAM 예산(1408 MiB) + ViT 행 캐시(512 MiB ≈ 50장) + 이미지 프리필 슬라이스/새치기(FILL_IMAGES=1) + img_buf 스트리밍 윈도우(128K) · 누적 픽셀(4G, 단장 128M 방어 유지) · 누적 이미지 수(1024장)
DEFAULT_IMAGE_MEMO="4096"
DEFAULT_IMAGE_ROWS_BUDGET_MIB="1408"
DEFAULT_IMAGE_ROWS_CACHE_MIB="512"
DEFAULT_FILL_IMAGES="1"
DEFAULT_MAX_IMAGE_TOKENS="131072"
DEFAULT_MAX_IMAGE_PIXELS="4294967296"
# OPT-1 + mlock 스왑 방지 + L1 우선(80%) 캐시: rank 0(2g+3g, ViT 상주) 512 MiB / rank 1(3g+4g) 768 MiB (L1 614 MiB RAM 고정 > 기존 클램핑 L1 566 MiB, RAM -365 MiB 절감으로 VmSwap=0 유지)
DEFAULT_ENGRAM_CACHE_R0="512"
DEFAULT_ENGRAM_CACHE_R1="768"
# 64K+ 롱컨텍스트 2-stage IU4 근사 인덱서 기본값: Mode 3 (B=2->4K, 150K/384K HC flip 0건 · NIAH 10/10 · 384K +7% 가속, 0=Exact BF16)
DEFAULT_INDEX_APPROX="3"
# RDMA 프리필 청크 기본값: 8192 (2x4096 split-zip + 콤팩트 슬랩 4352 KiB + direct 163840 KiB → 2,400+ tok/s; --prefill-chunk=4096|2048 선택 가능)
DEFAULT_PREFILL_CHUNK_RDMA="8192"

refresh_node0_urls() {
  if [ -s "$NODE0_IP_FILE" ]; then
    NODE0_LAN_IP=$(tr -d '[:space:]' < "$NODE0_IP_FILE")
  else
    NODE0_LAN_IP=$(ssh -G "$NODE0_SSH" 2>/dev/null | awk '/^hostname / {print $2; exit}')
  fi
  NODE0_LAN_IP="${NODE0_LAN_IP:-10.42.0.1}"
  HTTP_BASE="http://${NODE0_LAN_IP}:${HTTP_PORT}"
  HTTPS_BASE="https://${NODE0_LAN_IP}:${HTTPS_PORT}"
}
refresh_node0_urls

CONF_DIR="${HOME}/tfp/run/conf"
FIRST_LIGHT="${HOME}/tfp/deploy/current/tools/dsv41-hip/first_light.sh"

# conf의 DEPLOY_DIR에 대응하는 first_light.sh를 우선 사용 (미존재 시 current 폴백)
resolve_first_light() {
  local conf="$1"
  local deploy_dir=""
  if [ -n "$conf" ] && [ -f "$conf" ]; then
    deploy_dir=$(sed -nE "s/^[[:space:]]*DEPLOY_DIR=['\"]?([^'\"#[:space:]]+).*/\1/p" "$conf" | tail -n 1)
    deploy_dir="${deploy_dir//\$HOME/$HOME}"
    deploy_dir="${deploy_dir//\$\{HOME\}/$HOME}"
    deploy_dir="${deploy_dir/#\~/$HOME}"
  fi
  if [ -n "$deploy_dir" ] && [ -x "${deploy_dir}/tools/dsv41-hip/first_light.sh" ]; then
    echo "${deploy_dir}/tools/dsv41-hip/first_light.sh"
  else
    echo "$FIRST_LIGHT"
  fi
}
KEY_FILE="${STATE_DIR}/api_key"
ACTIVE_FILE="${STATE_DIR}/active_conf"
ACTIVE_ENGINE_FILE="${STATE_DIR}/active_engine"
MISTRAL5_ACTIVE_ENV="${STATE_DIR}/mistral5_active.env"
CA_CERT="${HOME}/ai/serving/ca.crt"
PI_MODELS="${HOME}/ai/serving/pi-agent/models.json"

# Mistral 5 Flash 422B FITQ 2.0 (WarpGrid ROCm TP=2 + Dual-Rail USB4-RDMA) 경로
WARPGRID_BIN_R1="/home/ubuntu/ai/warpgrid/warpgrid"
WARPGRID_BIN_R0="/home/ubuntu/warpgrid/warpgrid"
MISTRAL5_MODEL_DIR="/home/ubuntu/models/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw"
MISTRAL5_ABLIT_DIR="/home/ubuntu/models/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw-ablit"
MISTRAL5_TP_MASTER="10.42.0.1:29500"
MISTRAL5_LOG_R1="${HOME}/warpgrid_tp2_r1.log"
MISTRAL5_LOG_R0_REMOTE="\$HOME/warpgrid_tp2_r0.log"

CONF_FITQ2_STOCK="${CONF_DIR}/fitq2-325-final-8k-bench.conf"
CONF_FITQ2_UNBOUND="${CONF_DIR}/fitq2-325-unbound.conf"
CONF_UNBOUND="${CONF_DIR}/fitq1214-dspark-524k-1mcache-vision-unbound.conf"
CONF_STOCK="${CONF_DIR}/fitq1214-dspark-524k-1mcache-vision.conf"
CONF_UNBOUND_16K="${CONF_DIR}/fitq1214-dspark-unbound.conf"
CONF_STOCK_16K="${CONF_DIR}/fitq1214-dspark.conf"
FITQ15_SIDECAR_DIR="${HOME}/fitq15_sidecars"
FITQ15_SIDECAR_TAG="fitq15-pro-apex"
FITQ15_UNBOUND_SIDECAR_TAG="fitq15-pro-apex-unbound"

mkdir -p "$STATE_DIR"

c_green='\033[1;32m'
c_yellow='\033[1;33m'
c_red='\033[1;31m'
c_cyan='\033[1;36m'
c_reset='\033[0m'

info()  { echo -e "${c_cyan}[INFO]${c_reset} $*"; }
ok()    { echo -e "${c_green}[ OK ]${c_reset} $*"; }
warn()  { echo -e "${c_yellow}[WARN]${c_reset} $*"; }
err()   { echo -e "${c_red}[ERR ]${c_reset} $*" >&2; }

wait_node0() {
  local tries=0
  while ! ssh -n -o BatchMode=yes -o ConnectTimeout=3 "$NODE0_SSH" "true" 2>/dev/null; do
    tries=$((tries + 1))
    if [ "$tries" -ge 10 ]; then
      err "node0 ($NODE0_LAN_IP) SSH 연결 실패. node0 전원이 켜져 있는지 확인하세요."
      return 1
    fi
    warn "node0 부팅/네트워크 대기 중... (${tries}/10)"
    sleep 3
  done
  return 0
}

check_running_strixfold() {
  local p1 p0
  p1=$(pgrep -x 'tf-dsv41-lanes' 2>/dev/null || true)
  p0=$(ssh -n -o ConnectTimeout=3 "$NODE0_SSH" "pgrep -x 'tensorfold-nati' 2>/dev/null || true" 2>/dev/null || true)
  if [ -n "$p1" ] || [ -n "$p0" ]; then
    return 0
  fi
  return 1
}

check_running_warpgrid() {
  local w1 w0
  w1=$(pgrep -x 'warpgrid' 2>/dev/null || true)
  w0=$(ssh -n -o ConnectTimeout=3 "$NODE0_SSH" "pgrep -x 'warpgrid' 2>/dev/null || true" 2>/dev/null || true)
  if [ -n "$w1" ] || [ -n "$w0" ]; then
    return 0
  fi
  return 1
}

check_running() {
  local p1 w1 r0
  p1=$(pgrep -x 'tf-dsv41-lanes' 2>/dev/null || true)
  w1=$(pgrep -x 'warpgrid' 2>/dev/null || true)
  if [ -n "$p1" ] || [ -n "$w1" ]; then
    return 0
  fi
  r0=$(ssh -n -o ConnectTimeout=3 "$NODE0_SSH" "pgrep -x 'tensorfold-nati' 2>/dev/null || pgrep -x 'warpgrid' 2>/dev/null || true" 2>/dev/null || true)
  if [ -n "$r0" ]; then
    return 0
  fi
  return 1
}

detect_active_engine() {
  if check_running_warpgrid; then
    echo "warpgrid"
  elif check_running_strixfold; then
    echo "strixfold"
  else
    echo "none"
  fi
}

ensure_https_proxy() {
  ssh "$NODE0_SSH" "systemctl --user is-active --quiet strixfold-https-proxy.service || systemctl --user start strixfold-https-proxy.service"
}

detect_transport() {
  if ls /sys/class/infiniband/usb4_rdma* >/dev/null 2>&1; then
    echo "rdma"
  elif ip link show thunderbolt0 >/dev/null 2>&1; then
    echo "tcp"
  else
    echo "none"
  fi
}

find_rdma_pair() {
  usb4_find_rdma_pair "$NODE0_SSH"
}

show_usb4_speeds() {
  local r1 r0 c1 ok1 s1 c0 ok0 s0
  r1=$(usb4_scan_local_speeds 2>/dev/null || echo "0|0|")
  r0=$(ssh "$NODE0_SSH" "$USB4_SPEED_SCAN_CMD" 2>/dev/null || echo "0|0|")
  IFS='|' read -r c1 ok1 s1 <<< "$r1"
  IFS='|' read -r c0 ok0 s0 <<< "$r0"
  echo "  링크 속도: node1=[${s1:-없음}] | node0=[${s0:-없음}]"
  if [ "${c1:-0}" -lt 2 ] || [ "${ok1:-0}" -lt 2 ] || [ "${c0:-0}" -lt 2 ] || [ "${ok0:-0}" -lt 2 ]; then
    warn "USB4 링크가 정상 40G + 40G (80 Gbps) 상태가 아닙니다! (케이블 불량/접촉 이슈 또는 HW 점검 필요)"
    warn "  정밀 점검: ~/ai/StrixFold/tools/dsv41-hip/usb4_cable_test.sh"
  fi
}

apply_transport_to_conf() {
  local conf=$1 mode=$2 dev0=${3:-} dev1=${4:-} chunk_opt=${5:-}
  local prev_tr=""
  prev_tr=$(awk -F= '/^TRANSPORT=/{print $2; exit}' "$conf" 2>/dev/null || true)
  if [ "$mode" = "rdma" ]; then
    if [ -z "$dev0" ] || [ -z "$dev1" ]; then
      local pair
      pair=$(find_rdma_pair)
      read -r dev0 dev1 <<< "$pair"
    fi
    dev0="${dev0:-usb4_rdma0}"
    dev1="${dev1:-usb4_rdma0}"
    local prefill_chunk="${chunk_opt:-$DEFAULT_PREFILL_CHUNK_RDMA}"
    local direct_kib="163840"
    case "$prefill_chunk" in
      8192) direct_kib="163840" ;;
      4096|2048) direct_kib="81920" ;;
      *) direct_kib="163840" ;;
    esac
    upsert_conf_key "$conf" "RANK0_HOST" "${NODE0_SSH}"
    upsert_conf_key "$conf" "MASTER_IP" "10.42.0.1"
    upsert_conf_key "$conf" "TRANSPORT" "rdma"
    upsert_conf_key "$conf" "RDMA_DEV0" "${dev0}"
    upsert_conf_key "$conf" "RDMA_DEV1" "${dev1}"
    upsert_conf_key "$conf" "RDMA_GID" "1"
    upsert_conf_key "$conf" "TP_STRIPE" ""
    upsert_conf_key "$conf" "COLL_KIND" "rdma"
    upsert_conf_key "$conf" "COLL_PROXY_CPU" "15"
    upsert_conf_key "$conf" "ENGINE_CPUS" "0-14,16-30"
    upsert_conf_key "$conf" "COLL_SLOT_KIB" "4352"
    upsert_conf_key "$conf" "COLL_DIRECT_KIB" "$direct_kib"
    upsert_conf_key "$conf" "COLL_PROXY_STRIPE_KIB" "0"
    upsert_conf_key "$conf" "PREFILL_CHUNK" "$prefill_chunk"
    if [ "$prev_tr" != "rdma" ] || ! grep -qE '^ROUND_MS=' "$conf" 2>/dev/null; then
      upsert_conf_key "$conf" "ROUND_MS" "32.2,39.4,44.8,50.6,55.8,59.5,64.5,70.0,75.5,81.0,86.0,90.5,94.5,98.0,101.0,103.8"
    fi
    if [ "$prev_tr" != "rdma" ] || ! grep -qE '^DRAFT_MS=' "$conf" 2>/dev/null; then
      upsert_conf_key "$conf" "DRAFT_MS" "3.8"
    fi
  else
    local prefill_chunk="${chunk_opt:-2048}"
    upsert_conf_key "$conf" "RANK0_HOST" "node0"
    upsert_conf_key "$conf" "MASTER_IP" "10.40.0.1"
    upsert_conf_key "$conf" "TRANSPORT" "tcp"
    upsert_conf_key "$conf" "RDMA_DEV0" ""
    upsert_conf_key "$conf" "RDMA_DEV1" ""
    upsert_conf_key "$conf" "RDMA_GID" "3"
    upsert_conf_key "$conf" "TP_STRIPE" "10.40.1.1"
    upsert_conf_key "$conf" "COLL_KIND" "proxy"
    upsert_conf_key "$conf" "COLL_PROXY_CPU" "6"
    upsert_conf_key "$conf" "COLL_PROXY_CPU2" "7"
    upsert_conf_key "$conf" "ENGINE_CPUS" "0-5,8-21,24-31"
    upsert_conf_key "$conf" "COLL_SLOT_KIB" "4352"
    upsert_conf_key "$conf" "COLL_DIRECT_KIB" ""
    upsert_conf_key "$conf" "COLL_PROXY_STRIPE_KIB" "16"
    upsert_conf_key "$conf" "PREFILL_CHUNK" "$prefill_chunk"
    if [ "$prev_tr" != "tcp" ] || ! grep -qE '^ROUND_MS=' "$conf" 2>/dev/null; then
      upsert_conf_key "$conf" "ROUND_MS" "30.0,37.9,42.4,47.8,52.3,56.6,60.6,64.6,68.6,72.6,76.5,80.2,83.8,87.3,90.8,94.2"
    fi
    if [ "$prev_tr" != "tcp" ] || ! grep -qE '^DRAFT_MS=' "$conf" 2>/dev/null; then
      upsert_conf_key "$conf" "DRAFT_MS" "5.4"
    fi
  fi
}

upsert_conf_key() {
  local conf=$1 key=$2 val=$3
  if grep -qE "^${key}=" "$conf" 2>/dev/null; then
    sed -i "s|^${key}=.*|${key}=${val}|" "$conf"
  else
    [ -s "$conf" ] && [ "$(tail -c 1 "$conf" | wc -l)" -eq 0 ] && printf '\n' >> "$conf"
    printf '%s=%s\n' "$key" "$val" >> "$conf"
  fi
}

apply_cut_in_to_conf() {
  local conf=$1 tokens=$2 body_mib=${3:-$DEFAULT_BODY_LIMIT_MIB} max_pixels=${4:-$DEFAULT_MAX_IMAGE_PIXELS} max_image_tokens=${5:-$DEFAULT_MAX_IMAGE_TOKENS} thinking=${6:-$DEFAULT_THINKING} thinking_budget=${7:-$DEFAULT_THINKING_BUDGET} thinking_budget_mode=${8:-$DEFAULT_THINKING_BUDGET_MODE} thinking_budget_auto=${9:-$DEFAULT_THINKING_BUDGET_AUTO} freq_pen=${10:-$DEFAULT_FREQUENCY_PENALTY} pres_pen=${11:-$DEFAULT_PRESENCE_PENALTY} rep_pen=${12:-$DEFAULT_REPETITION_PENALTY} pen_win=${13:-$DEFAULT_PENALTY_WINDOW} index_approx=${14:-$DEFAULT_INDEX_APPROX}
  upsert_conf_key "$conf" "INDEX_APPROX" "$index_approx"
  upsert_conf_key "$conf" "THINKING" "$thinking"
  upsert_conf_key "$conf" "THINKING_BUDGET" "$thinking_budget"
  upsert_conf_key "$conf" "THINKING_BUDGET_MODE" "$thinking_budget_mode"
  upsert_conf_key "$conf" "THINKING_BUDGET_AUTO" "$thinking_budget_auto"
  upsert_conf_key "$conf" "LOOP_GUARD" "1"
  upsert_conf_key "$conf" "FREQUENCY_PENALTY" "$freq_pen"
  upsert_conf_key "$conf" "PRESENCE_PENALTY" "$pres_pen"
  upsert_conf_key "$conf" "REPETITION_PENALTY" "$rep_pen"
  upsert_conf_key "$conf" "PENALTY_WINDOW" "$pen_win"
  upsert_conf_key "$conf" "COLL_PROGRESS_MS" "$DEFAULT_COLL_PROGRESS_MS"
  upsert_conf_key "$conf" "HTTP_BODY_LIMIT_MIB" "$body_mib"
  upsert_conf_key "$conf" "ENGRAM_ROW_CACHE_MIB_R0" "$DEFAULT_ENGRAM_CACHE_R0"
  upsert_conf_key "$conf" "ENGRAM_ROW_CACHE_MIB_R1" "$DEFAULT_ENGRAM_CACHE_R1"
  if grep -q '^MODALITIES=text_image' "$conf" 2>/dev/null; then
    upsert_conf_key "$conf" "IMAGE_MEMO" "$DEFAULT_IMAGE_MEMO"
    upsert_conf_key "$conf" "IMAGE_ROWS_BUDGET_MIB" "$DEFAULT_IMAGE_ROWS_BUDGET_MIB"
    upsert_conf_key "$conf" "IMAGE_ROWS_CACHE_MIB" "$DEFAULT_IMAGE_ROWS_CACHE_MIB"
    upsert_conf_key "$conf" "MAX_IMAGE_TOKENS" "$max_image_tokens"
    upsert_conf_key "$conf" "FILL_IMAGES" "$DEFAULT_FILL_IMAGES"
    if [ "${max_pixels:-0}" -gt 0 ] 2>/dev/null; then
      upsert_conf_key "$conf" "MAX_IMAGE_PIXELS" "$max_pixels"
    else
      upsert_conf_key "$conf" "MAX_IMAGE_PIXELS" ""
    fi
  fi
  if [ "${tokens:-0}" -gt 0 ] 2>/dev/null; then
    upsert_conf_key "$conf" "FILL_SLICE_MS" "$DEFAULT_CUT_IN_SLICE_MS"
    upsert_conf_key "$conf" "FILL_CUT_IN" "$tokens"
  else
    upsert_conf_key "$conf" "FILL_SLICE_MS" "1000"
    upsert_conf_key "$conf" "FILL_CUT_IN" ""
  fi
}

parse_max_pixels() {
  local raw="${1,,}"
  case "$raw" in
    ""|default|4g|4gi|4096m|4096mi) echo "4294967296" ;;
    2g|2gi|2048m|2048mi)            echo "2147483648" ;;
    1g|1gi|1024m|1024mi)            echo "1073741824" ;;
    512m|512mi)                     echo "536870912" ;;
    256m|256mi)                     echo "268435456" ;;
    128m|128mi)                     echo "134217728" ;;
    *m|*mi)
      local num="${raw%mi}"
      num="${num%m}"
      if [[ "$num" =~ ^[0-9]{1,4}$ ]] && [ "$((10#$num))" -ge 1 ] && [ "$((10#$num))" -le 4096 ]; then
        echo "$((10#$num * 1048576))"
      else
        return 1
      fi
      ;;
    *)
      if [[ "$raw" =~ ^[0-9]{7,10}$ ]] && [ "$((10#$raw))" -ge 1048576 ] && [ "$((10#$raw))" -le 4294967296 ]; then
        echo "$((10#$raw))"
      else
        return 1
      fi
      ;;
  esac
}

parse_max_image_tokens() {
  local raw="${1,,}"
  case "$raw" in
    ""|default|128k) echo "131072" ;;
    96k)             echo "98304" ;;
    64k)             echo "65536" ;;
    32k)             echo "32768" ;;
    16k)             echo "16384" ;;
    4k)              echo "4096" ;;
    *k)
      local num="${raw%k}"
      if [[ "$num" =~ ^[0-9]{1,3}$ ]] && [ "$((10#$num))" -ge 1 ] && [ "$((10#$num))" -le 128 ]; then
        echo "$((10#$num * 1024))"
      else
        return 1
      fi
      ;;
    *)
      if [[ "$raw" =~ ^[0-9]{4,6}$ ]] && [ "$((10#$raw))" -ge 1024 ] && [ "$((10#$raw))" -le 131072 ]; then
        echo "$((10#$raw))"
      else
        return 1
      fi
      ;;
  esac
}

cmd_status() {
  echo "============================================================"
  echo " StrixFold 2노드 클러스터 상태"
  echo "============================================================"

  # Batch ALL node0 status probes into a SINGLE SSH round-trip (saves ~1–2s vs 10 separate SSH calls)
  local probe_cmd='
    p0=$(pgrep -x tensorfold-nati 2>/dev/null | tr "\n" " ")
    w0=$(pgrep -x warpgrid 2>/dev/null | tr "\n" " ")
    prx=$(systemctl --user is-active strixfold-https-proxy.service 2>/dev/null || echo inactive)
    iommu=$(grep -qw amd_iommu=off /proc/cmdline && echo off || echo on)
    h2h=$([ -f /run/gtr9-usb4-h2h.applied ] && echo 1 || echo 0)
    mem=$(awk "/^MemAvailable:/ {a=\$2} /^CmaFree:/ {c=\$2} END {u=a-c; if(u<0) u=0; printf \"%.2f|%.2f\", u/1048576, c/1048576}" /proc/meminfo)
    gtt=$(cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -n1 | awk "{printf \"%.2f\", \$1/1073741824}")
    cnt=0; ok40=0; us=""
    for d in /sys/bus/thunderbolt/devices/*-*; do
      [ -f "$d/rx_speed" ] || continue
      cnt=$((cnt+1))
      rx=$(cat "$d/rx_speed" 2>/dev/null || echo "?"); rxl=$(cat "$d/rx_lanes" 2>/dev/null || echo "?")
      tx=$(cat "$d/tx_speed" 2>/dev/null || echo "?"); txl=$(cat "$d/tx_lanes" 2>/dev/null || echo "?")
      if [ "$rx" = "20.0 Gb/s" ] && [ "$rxl" = "2" ] && [ "$tx" = "20.0 Gb/s" ] && [ "$txl" = "2" ]; then
        ok40=$((ok40+1)); us="${us}$(basename "$d")(40G) "
      else
        us="${us}$(basename "$d")(WARN:${rx}x${rxl}/${tx}x${txl}) "
      fi
    done
    tmode=$(tr -d "[:space:]" < /var/lib/strixfold-thermal/mode 2>/dev/null || echo "?")
    tstat=$(tr -d "\r\n" < /run/strixfold-thermal/status.json 2>/dev/null || true)
    rdma=""
    for d in /sys/class/infiniband/usb4_rdma*; do
      [ -e "$d" ] && rdma="${rdma}$(basename "$d") $(cat "$d/node_desc");"
    done
    printf "P0=%s\nW0=%s\nPRX=%s\nIOMMU=%s\nH2H=%s\nMEM=%s\nGTT=%s\nUSB=%d|%d|%s\nTMODE=%s\nTSTAT=%s\nRDMA=%s\n" \
      "$p0" "$w0" "$prx" "$iommu" "$h2h" "$mem" "${gtt:-0.00}" "$cnt" "$ok40" "${us% }" "$tmode" "$tstat" "$rdma"
  '
  local r0_raw
  if ! r0_raw=$(ssh -n -o BatchMode=yes -o ConnectTimeout=4 "$NODE0_SSH" "$probe_cmd" 2>/dev/null); then
    if ! wait_node0; then return 1; fi
    r0_raw=$(ssh -n -o BatchMode=yes -o ConnectTimeout=4 "$NODE0_SSH" "$probe_cmd" 2>/dev/null) || r0_raw=""
  fi

  local r_p0="" r_w0="" r_prx="inactive" r_iommu="?" r_h2h="0" r_mem="0.00|0.00" r_gtt="0.00" r_usb="0|0|" r_tmode="?" r_tstat="" r_rdma=""
  local k v
  while IFS='=' read -r k v; do
    case "$k" in
      P0) r_p0="$v" ;; W0) r_w0="$v" ;; PRX) r_prx="$v" ;; IOMMU) r_iommu="$v" ;; H2H) r_h2h="$v" ;;
      MEM) r_mem="$v" ;; GTT) r_gtt="$v" ;; USB) r_usb="$v" ;;
      TMODE) r_tmode="$v" ;; TSTAT) r_tstat="$v" ;; RDMA) r_rdma="$v" ;;
    esac
  done <<< "$r0_raw"

  echo "[1] 실행 중인 LLM 서버:"
  local p1 w1
  p1=$(pgrep -x 'tf-dsv41-lanes' 2>/dev/null || true)
  w1=$(pgrep -x 'warpgrid' 2>/dev/null || true)
  if [ -n "$w1" ] || [ -n "${r_w0// /}" ]; then
    if [ -f "$MISTRAL5_ACTIVE_ENV" ]; then
      # shellcheck disable=SC1090
      source "$MISTRAL5_ACTIVE_ENV"
      ok "실행 중 [Mistral 5 Flash 422B FITQ 2.0 · WarpGrid TP=2]"
      echo "  프로필: MODEL=${M5_MODEL_ID:-mistral5-flash-fitq2} | VARIANT=${M5_VARIANT:-orig} | MTP_K=${M5_DRAFT_K:-0} (ngram=${M5_SPEC_NGRAM:-0}, nvfp4=${M5_DRAFT_NVFP4:-0}) | CTX=${M5_CTX:-32768} | SLOTS=${M5_SLOTS:-1} | CHUNK=${M5_CHUNK:-512} | TRANSPORT=${M5_TRANSPORT:-rdma} (${M5_RDMA_DEV0:-?} <-> ${M5_RDMA_DEV1:-?}) | THINK_BUDGET=${M5_THINK_BUDGET:-0} | TEMP=${M5_TEMP:-0.0}"
    else
      ok "실행 중 [Mistral 5 Flash · WarpGrid TP=2] (node0 pid=${r_w0// /} / node1 pid=${w1:-없음})"
    fi
  elif [ -n "$p1" ] || [ -n "${r_p0// /}" ]; then
    local mode_label="알 수 없음"
    if [ -f "$ACTIVE_FILE" ]; then
      local active_conf
      active_conf=$(cat "$ACTIVE_FILE")
      mode_label=$(basename "$active_conf")
      ok "실행 중 (설정: ${mode_label})"
      if [ -f "$active_conf" ]; then
        awk -F= '
          /^CONTEXT=/          {ctx=$2}
          /^POOL=/             {pool=$2}
          /^MAX_IMAGE_TOKENS=/ {img=$2}
          /^MAX_IMAGE_PIXELS=/ {imgpx=$2}
          /^IMAGE_MEMO=/       {imemo=$2}
          /^IMAGE_ROWS_CACHE_MIB=/ {irc=$2}
          /^PROMPT_CACHE_GIB=/ {cache=$2}
          /^PARALLEL=/         {par=$2}
          /^THINKING=/         {think=$2}
          /^THINKING_BUDGET=/  {tbud=$2}
          /^THINKING_BUDGET_MODE=/ {tmode=$2}
          /^THINKING_BUDGET_AUTO=/ {tauto=$2}
          /^FREQUENCY_PENALTY=/    {fpen=$2}
          /^PRESENCE_PENALTY=/     {ppen=$2}
          /^REPETITION_PENALTY=/   {rpen=$2}
          /^PENALTY_WINDOW=/       {pwin=$2}
          /^FILL_SLICE_MS=/        {slice=$2}
          /^FILL_CUT_IN=/          {cutin=$2}
          /^FILL_IMAGES=/          {fimg=$2}
          /^HTTP_BODY_LIMIT_MIB=/  {bmib=$2}
          /^ENGRAM_ROW_CACHE_MIB=/    {ec=$2}
          /^ENGRAM_ROW_CACHE_MIB_R0=/ {ecr0=$2}
          /^ENGRAM_ROW_CACHE_MIB_R1=/ {ecr1=$2}
          /^INDEX_APPROX=/            {idxa=$2}
          END {
            fimg_s = (fimg == "1") ? "+img" : ""
            ci = (cutin != "" && cutin != "0") ? ("ON(" cutin "t/" (slice?slice:"1000") "ms" fimg_s ")") : ("OFF" fimg_s)
            r0 = (ecr0 != "" ? ecr0 : (ec != "" ? ec : "0"))
            r1 = (ecr1 != "" ? ecr1 : (ec != "" ? ec : "0"))
            ec_s = (r0 == r1) ? (r0 "MiB") : (r0 "/" r1 "MiB")
            idx_s = (idxa != "" && idxa != "0") ? ("M" idxa) : "OFF"
            px_m = (imgpx != "" && imgpx != "0") ? int(imgpx / 1048576) : 128
            th_s = (think!=""?think:"0")
            tm = (tmode?tmode:"hard")
            ta = (tauto == "0") ? "/no-auto" : "/auto"
            if (tbud != "" && tbud != "0") th_s = th_s "(" tbud "t/" tm ta ")"
            else th_s = th_s "(" tm ta ")"
            pen_s = ""
            if ((fpen+0) != 0) pen_s = pen_s (pen_s?",":"") "f=" fpen
            if ((ppen+0) != 0) pen_s = pen_s (pen_s?",":"") "p=" ppen
            if (rpen != "" && (rpen+0) != 1) pen_s = pen_s (pen_s?",":"") "r=" rpen
            if (pen_s == "") pen_s = "OFF"
            else pen_s = pen_s "/w" (pwin?pwin:"128")
            printf "  프로필: CONTEXT=%s | POOL=%s | PARALLEL=%s | THINKING=%s | PEN=%s | IDX_APX=%s | IMG=%sT/%dMP(memo=%s,rc=%sM) | CACHE=%sG | CUT_IN=%s | BODY=%sM | ENGRAM=%s\n",
              (ctx?ctx:"?"), (pool?pool:"?"), (par?par:"?"), th_s, pen_s, idx_s, (img?img:"4096"), px_m, (imemo?imemo:"0"), (irc?irc:"0"), (cache?cache:"0.5"), ci, (bmib?bmib:"32"), ec_s
          }' "$active_conf"
      fi
    else
      ok "실행 중 (설정: ${mode_label})"
    fi
  else
    echo "  중지됨 (유휴 상태)"
  fi

  echo "[2] API Key 프록시 (node0 HTTP:${HTTP_PORT} / HTTPS:${HTTPS_PORT}):"
  if [ "$r_prx" = "active" ]; then
    local hc
    hc=$(curl -sS --max-time 3 -o /dev/null -w "%{http_code}" "${HTTP_BASE}/health" 2>/dev/null || echo "000")
    if [ "$hc" = "200" ]; then
      ok "프록시 활성 (${HTTP_BASE}/v1 및 ${HTTPS_BASE}/v1 — 백엔드 정상 응답)"
    else
      ok "프록시 활성 (${HTTP_BASE}/v1 및 ${HTTPS_BASE}/v1 — LLM 백엔드 대기 중, HTTP ${hc})"
    fi
  else
    warn "프록시 중지됨 (start 시 자동 기동됨)"
  fi

  local tr_mode
  tr_mode=$(detect_transport)
  echo "[3] USB4 고속 직결 링크 (감지 모드: ${tr_mode^^}):"
  if [ "$tr_mode" = "rdma" ]; then
    local ctrl_ok="FAIL" pair dev0 dev1 iommu1 local_desc peer_desc
    ping -c1 -W1 10.42.0.1 >/dev/null 2>&1 && ctrl_ok="OK (10.42.0.1)"
    peer_desc=$(printf '%s' "$r_rdma" | tr ';' '\n')
    local_desc=$(for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done 2>/dev/null || true)
    pair=$(usb4_match_rdma_dual_pairs "$peer_desc" "$local_desc")
    read -r dev0 dev1 <<< "$pair"
    iommu1=$(grep -qw 'amd_iommu=off' /proc/cmdline && echo "off" || echo "on")
    echo "  전송 방식: USB4-over-RDMA (donnerkeule) | 10GbE 제어망: ${ctrl_ok}"
    echo "  RDMA 페어: node0=${dev0:-?} <-> node1=${dev1:-?} | amd_iommu: node1=${iommu1}, node0=${r_iommu}"
  else
    local p0_ok="FAIL" p1_ok="FAIL"
    ping -c1 -W1 10.40.0.1 >/dev/null 2>&1 && p0_ok="OK (10.40.0.1)"
    ping -c1 -W1 10.40.1.1 >/dev/null 2>&1 && p1_ok="OK (10.40.1.1)"
    echo "  전송 방식: USB4 Dual TCP (thunderbolt_net)"
    echo "  thunderbolt0: ${p0_ok} | thunderbolt1: ${p1_ok}"
  fi
  local c1 ok1 s1 c0 ok0 s0
  IFS='|' read -r c1 ok1 s1 <<< "$(usb4_scan_local_speeds)"
  IFS='|' read -r c0 ok0 s0 <<< "$r_usb"
  echo "  링크 속도: node1=[${s1% }] | node0=[${s0:-없음}]"
  if [ "${c1:-0}" -lt 2 ] || [ "${ok1:-0}" -lt 2 ] || [ "${c0:-0}" -lt 2 ] || [ "${ok0:-0}" -lt 2 ]; then
    warn "USB4 링크가 정상 40G + 40G (80 Gbps) 상태가 아닙니다! (케이블 불량/접촉 이슈 또는 HW 점검 필요)"
    warn "  정밀 점검: ~/ai/StrixFold/tools/dsv41-hip/usb4_cable_test.sh"
  fi
  echo -n "  node1 H2H: "; [ -f /run/gtr9-usb4-h2h.applied ] && echo "적용됨" || echo "미적용 (재부팅 직후라면 확인 필요)"
  echo "  node0 H2H: $([ "$r_h2h" = "1" ] && echo "적용됨" || echo "미적용")"

  echo "[4] 노드별 메모리 · GPU GTT:"
  awk '/^MemAvailable:/ {a=$2} /^CmaFree:/ {c=$2} END {u=a-c; if(u<0) u=0; printf "  node1: 실가용 %6.2f GiB (CmaFree %.2f GiB)\n", u/1048576, c/1048576}' /proc/meminfo
  cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -n1 | awk '{printf "  node1 GTT: %6.2f GiB\n", $1/1073741824}'
  local r_noncma r_cma
  IFS='|' read -r r_noncma r_cma <<< "$r_mem"
  printf "  node0: 실가용 %6.2f GiB (CmaFree %.2f GiB)\n" "${r_noncma:-0}" "${r_cma:-0}"
  printf "  node0 GTT: %6.2f GiB\n" "${r_gtt:-0}"
  echo "[5] 전력/팬 동적 제어 (Beelink GTR9 Pro 전용):"
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    echo "  상태: $(THERMAL_NODE0_MODE="$r_tmode" THERMAL_NODE0_STATUS="$r_tstat" "$THERMAL_CTL_SCRIPT" brief 2>/dev/null || echo '확인 불가')"
  else
    echo "  미설치"
  fi
  echo "============================================================"
}

cmd_info() {
  local api_key="(키 파일 없음: ${KEY_FILE})"
  [ -f "$KEY_FILE" ] && api_key=$(cat "$KEY_FILE")
  echo "============================================================"
  echo " StrixFold API & pi agent 접속 정보"
  echo "============================================================"
  echo "  LAN HTTP Base URL (권장, 인증서 불필요)"
  echo "    - OpenAI 호환      : ${HTTP_BASE}/v1"
  echo "  HTTPS Base URL (선택, ca.crt 필요)"
  echo "    - OpenAI 호환      : ${HTTPS_BASE}/v1"
  echo "    - Root CA 인증서   : ${CA_CERT}"
  echo "  API Key              : ${api_key}"
  echo "  pi agent models.json : ${PI_MODELS}"
  echo "  (로컬 설치 경로)     : ${HOME}/.pi/agent/models.json"
  echo ""
  echo "  [모델 ID 안내]"
  echo "   - DeepSeek (StrixFold)     : dsv41-fitq2-325 (Pure 2.0 Stock) / dsv41-fitq2-325-unbound (Pure 2.0 Unbound) / dsv41-fitq15* (1.5) / dsv41-fitq* (1.0)"
  echo "   - Mistral 5 Flash (TP=2)   : mistral5-flash-fitq2 (원본) / mistral5-flash-fitq2-ablit (비검열 Rank-1)"
  echo ""
  echo "  [pi agent 실행 (집 LAN — 인증서 설정 불필요)]"
  echo "   1) models.json 복사/붙여넣기 출력: ~/llm.sh models-json (자동 감지, 또는 --deepseek / --mistral5)"
  echo "      (텍스트 전용 출력: ~/llm.sh models-json --text-only | HTTPS: --https)"
  echo "   2) ~/.pi/agent/models.json 에 배치 후 'pi' 실행 → /model 에서 선택"
  echo "  [Standalone / node0 IP 전환]: ~/set_node0_ip.sh (또는 ~/llm.sh ip)"
  echo "============================================================"
}

cmd_models_json() {
  local use_https=0
  local text_only=0
  local ip_override=""
  local target_engine="auto"
  local arg
  for arg in "$@"; do
    case "$arg" in
      --https|https)         use_https=1 ;;
      --http|http)           use_https=0 ;;
      --text-only|text-only) text_only=1 ;;
      --mistral5|mistral5|m5) target_engine="warpgrid" ;;
      --deepseek|deepseek|dsv41) target_engine="strixfold" ;;
      --ip=*)                ip_override="${arg#--ip=}" ;;
      "") ;;
      *)
        err "알 수 없는 models-json 옵션: $arg (사용 가능: [--deepseek|--mistral5] [--http|--https] [--text-only] [--ip=192.168.x.x])"
        return 2
        ;;
    esac
  done

  if [ "$target_engine" = "auto" ]; then
    local live_eng
    live_eng=$(detect_active_engine)
    if [ "$live_eng" = "warpgrid" ]; then
      target_engine="warpgrid"
    else
      target_engine="strixfold"
    fi
  fi

  local target_ip="$ip_override"
  if [ -z "$target_ip" ]; then
    # Prefer internal 192.x LAN IP for copy-paste into external/LAN pi agent clients
    if [[ "$NODE0_LAN_IP" == 192.* ]]; then
      target_ip="$NODE0_LAN_IP"
    else
      target_ip=$(ssh -n -o BatchMode=yes -o ConnectTimeout=2 "$NODE0_SSH" \
        "ip -4 -o addr show | awk '\$4 ~ /^192\\./ {sub(/\\/.*/, \"\", \$4); print \$4; exit}'" 2>/dev/null || true)
      target_ip="${target_ip:-$NODE0_LAN_IP}"
    fi
  fi

  local api_key="YOUR_STRIXFOLD_API_KEY"
  [ -s "$KEY_FILE" ] && api_key=$(tr -d '[:space:]' < "$KEY_FILE")

  local scheme="http" port="$HTTP_PORT"
  if [ "$use_https" = 1 ]; then
    scheme="https"
    port="$HTTPS_PORT"
  fi
  local base="${scheme}://${target_ip}:${port}"

  if [ "$target_engine" = "warpgrid" ]; then
    local m5_id="mistral5-flash-fitq2" m5_ctx=32768 m5_label="Original"
    if [ -f "$MISTRAL5_ACTIVE_ENV" ]; then
      # shellcheck disable=SC1090
      source "$MISTRAL5_ACTIVE_ENV"
      m5_id="${M5_MODEL_ID:-$m5_id}"
      m5_ctx="${M5_CTX:-$m5_ctx}"
      [ "${M5_VARIANT:-orig}" = "ablit" ] && m5_label="Ablit"
    fi
    python3 - "$base" "$api_key" "$m5_id" "$m5_ctx" "$m5_label" <<'PY'
import json, sys
base, api_key, mid, ctx, label = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
data = {
    "providers": {
        "strixfold": {
            "baseUrl": f"{base}/v1",
            "api": "openai-completions",
            "apiKey": api_key,
            "models": [
                {
                    "id": mid,
                    "name": f"Mistral 5 Flash 422B FITQ 2.0 ({label}, {ctx // 1024}K, TP=2)",
                    "reasoning": True,
                    "input": ["text"],
                    "contextWindow": ctx,
                    "maxTokens": 16384,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "compat": {
                        "supportsStore": False,
                        "supportsDeveloperRole": True,
                        "supportsReasoningEffort": True,
                        "supportsUsageInStreaming": True,
                        "maxTokensField": "max_tokens",
                    },
                }
            ],
        }
    }
}
print(json.dumps(data, indent=2, ensure_ascii=False))
PY
    return 0
  fi

  local ctx=524288 active_model="dsv41-fitq2-325"
  if [ -f "$ACTIVE_FILE" ] && [ -f "$(cat "$ACTIVE_FILE")" ]; then
    local aconf cval mval
    aconf=$(cat "$ACTIVE_FILE")
    cval=$(awk -F= '/^CONTEXT=/{print $2; exit}' "$aconf")
    [[ "${cval:-}" =~ ^[0-9]+$ ]] && ctx="$cval"
    mval=$(awk -F= '/^SERVE_NAME=/{print $2; exit}' "$aconf" | tr -d "'\"")
    [ -n "${mval:-}" ] && active_model="$mval"
  fi
  local usable=$((ctx > 18 ? ctx - 18 : ctx))

  python3 - "$base" "$api_key" "$usable" "$text_only" "${SCRIPT_REAL_DIR}/pi_models.template.json" "$active_model" <<'PY'
import json, os, sys
base, api_key, usable, text_only, tpl_path, active_model = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5], sys.argv[6]
inputs = ["text"] if text_only else ["text", "image"]
if os.path.isfile(tpl_path):
    data = json.load(open(tpl_path, encoding="utf-8"))
else:
    data = {"providers": {}}
for pname, prov in data.get("providers", {}).items():
    if not pname.startswith("strixfold"):
        continue
    prov["apiKey"] = api_key
    prov["baseUrl"] = f"{base}/v1"
    for m in prov.get("models", []):
        m["id"] = active_model
        if active_model == "dsv41-fitq2-325-unbound":
            m["name"] = f"DeepSeek-V4.1-Flash 1214 FITQ 2.0 3.25bpw Unbound ({usable // 1024}K, {'Text' if text_only else 'Vision'})"
        elif active_model == "dsv41-fitq2-325":
            m["name"] = f"DeepSeek-V4.1-Flash 1214 FITQ 2.0 3.25bpw ({usable // 1024}K, {'Text' if text_only else 'Vision'})"
        elif active_model == "dsv41-fitq15-unbound":
            m["name"] = f"DeepSeek-V4.1-Flash 1214 FITQ 1.5 Pro Unbound ({usable // 1024}K, {'Text' if text_only else 'Vision'})"
        elif active_model == "dsv41-fitq15":
            m["name"] = f"DeepSeek-V4.1-Flash 1214 FITQ 1.5 Pro ({usable // 1024}K, {'Text' if text_only else 'Vision'})"
        elif active_model == "dsv41-fitq-unbound":
            m["name"] = f"DeepSeek-V4.1-Flash 1214 Unbound ({usable // 1024}K, {'Text' if text_only else 'Vision'})"
        m["contextWindow"] = usable
        m["input"] = inputs
        if text_only and "Vision" in m.get("name", ""):
            m["name"] = m["name"].replace("Vision", "Text")
print(json.dumps(data, indent=2, ensure_ascii=False))
PY
}

build_profile_conf() {
  local base_conf=$1 profile=$2 out_conf=$3 is_fitq2=${4:-0}
  cp -f "$base_conf" "$out_conf"
  upsert_conf_key "$out_conf" "DECODE_DIRECT" "1"
  upsert_conf_key "$out_conf" "MOE_PREFILL_BF16" "1"
  upsert_conf_key "$out_conf" "INDEX_APPROX" "$DEFAULT_INDEX_APPROX"
  if [ "$is_fitq2" = "1" ]; then
    upsert_conf_key "$out_conf" "DECODE_FP16_GATHER" "draft"
    upsert_conf_key "$out_conf" "ATTN_SPLITS_PAR4" "draft"
    upsert_conf_key "$out_conf" "L2_PREFETCH" "1"
    upsert_conf_key "$out_conf" "L2_PREFETCH_MIB" "16"
    upsert_conf_key "$out_conf" "ENGRAM_PIN_SCALES" "1"
    upsert_conf_key "$out_conf" "DRAFT_TEMPERATURE" "1.0"
    upsert_conf_key "$out_conf" "MAX_IMAGES" "1024"
    upsert_conf_key "$out_conf" "MAX_IMAGE_TOKENS" "32768"
    upsert_conf_key "$out_conf" "MEMORY_LIMIT_GB" "118"
    upsert_conf_key "$out_conf" "MEMORY_RESERVE_GIB" "3"
    upsert_conf_key "$out_conf" "PEAK_GIB" "110"
    upsert_conf_key "$out_conf" "PROMPT_DISK_GIB" "64"
    case "$profile" in
      524k)
        upsert_conf_key "$out_conf" "CONTEXT" "524288"
        upsert_conf_key "$out_conf" "POOL" "1048576"
        upsert_conf_key "$out_conf" "PROMPT_CACHE_GIB" "1.0"
        ;;
      wide)
        upsert_conf_key "$out_conf" "CONTEXT" "524288"
        upsert_conf_key "$out_conf" "POOL" "2097152"
        upsert_conf_key "$out_conf" "PROMPT_CACHE_GIB" "0.5"
        ;;
      1m)
        upsert_conf_key "$out_conf" "CONTEXT" "1046528"
        upsert_conf_key "$out_conf" "POOL" "2097152"
        upsert_conf_key "$out_conf" "PROMPT_CACHE_GIB" "0.5"
        ;;
      16k)
        upsert_conf_key "$out_conf" "CONTEXT" "16384"
        upsert_conf_key "$out_conf" "POOL" "16384"
        upsert_conf_key "$out_conf" "MAX_IMAGE_TOKENS" "8192"
        upsert_conf_key "$out_conf" "PROMPT_CACHE_GIB" "0.5"
        ;;
      *)
        err "알 수 없는 프로필: $profile (사용 가능: 524k | 1m | wide | 16k)"
        return 2
        ;;
    esac
    return 0
  fi
  case "$profile" in
    524k)
      upsert_conf_key "$out_conf" "CONTEXT" "524288"
      upsert_conf_key "$out_conf" "POOL" "1048576"
      upsert_conf_key "$out_conf" "MAX_IMAGES" "1024"
      upsert_conf_key "$out_conf" "MAX_IMAGE_TOKENS" "131072"
      upsert_conf_key "$out_conf" "PROMPT_CACHE_GIB" "0.5"
      upsert_conf_key "$out_conf" "MEMORY_LIMIT_GB" "111"
      upsert_conf_key "$out_conf" "MEMORY_RESERVE_GIB" "7"
      upsert_conf_key "$out_conf" "PEAK_GIB" "108"
      ;;
    1m)
      upsert_conf_key "$out_conf" "CONTEXT" "1046528"
      upsert_conf_key "$out_conf" "POOL" "2097152"
      upsert_conf_key "$out_conf" "MAX_IMAGES" "1024"
      upsert_conf_key "$out_conf" "MAX_IMAGE_TOKENS" "131072"
      upsert_conf_key "$out_conf" "PROMPT_CACHE_GIB" "0.5"
      upsert_conf_key "$out_conf" "MEMORY_LIMIT_GB" "113"
      upsert_conf_key "$out_conf" "MEMORY_RESERVE_GIB" "6"
      upsert_conf_key "$out_conf" "PEAK_GIB" "109"
      ;;
    wide)
      upsert_conf_key "$out_conf" "CONTEXT" "524288"
      upsert_conf_key "$out_conf" "POOL" "2097152"
      upsert_conf_key "$out_conf" "MAX_IMAGES" "1024"
      upsert_conf_key "$out_conf" "MAX_IMAGE_TOKENS" "131072"
      upsert_conf_key "$out_conf" "PROMPT_CACHE_GIB" "1.0"
      upsert_conf_key "$out_conf" "MEMORY_LIMIT_GB" "113"
      upsert_conf_key "$out_conf" "MEMORY_RESERVE_GIB" "6"
      upsert_conf_key "$out_conf" "PEAK_GIB" "109"
      ;;
    16k)
      ;;
    *)
      err "알 수 없는 프로필: $profile (사용 가능: 524k | 1m | wide | 16k)"
      return 2
      ;;
  esac
}

sync_pi_models_context() {
  local ctx=$1
  # StrixFold usableContext(CONTEXT, ROUND_ROWS=16) = CONTEXT - 18 (e.g., 524288 -> 524270)
  local usable=$((ctx > 18 ? ctx - 18 : ctx))
  local target
  for target in "$PI_MODELS" "${HOME}/.pi/agent/models.json"; do
    [ -f "$target" ] || continue
    python3 - "$target" "$usable" <<'PY'
import json, sys
path, ctx = sys.argv[1], int(sys.argv[2])
try:
    data = json.load(open(path))
except Exception:
    sys.exit(0)
changed = False
for pname, prov in data.get("providers", {}).items():
    if not pname.startswith("strixfold"):
        continue
    for m in prov.get("models", []):
        if m.get("contextWindow") != ctx:
            m["contextWindow"] = ctx
            changed = True
if changed:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
PY
  done
}

cmd_start_mistral5() {
  local variant="orig"
  local ctx=32768
  local slots=1
  local chunk=512
  local transport="rdma"
  local thermal_mode="off"
  local thinking_budget=0
  local reserve_answer=0
  local temp="0.0"
  local draft_k=3
  local spec_ngram=0
  local draft_nvfp4=0
  local arg

  for arg in "$@"; do
    case "$arg" in
      mistral5|m5|nemochonk|mistral5-flash|--mistral5) ;;
      --orig|orig|--stock|stock)          variant="orig" ;;
      --ablit|ablit|--unbound|unbound)    variant="ablit" ;;
      --mtp|--mtp=on|--mtp=1|mtp)         draft_k=3 ;;
      --no-mtp|--mtp=off|--mtp=0|no-mtp)  draft_k=0 ;;
      --draft-k=*|--mtp=*)
        local kv="${arg#*=}"
        if [[ "$kv" =~ ^[0-5]$ ]]; then
          draft_k="$kv"
        else
          err "알 수 없는 --draft-k 값: '${kv}' (사용 가능: 0 [OFF] ~ 5, 파레토 권장: 3)"
          return 2
        fi
        ;;
      --spec-ngram|spec-ngram|--ngram)    spec_ngram=1 ;;
      --no-spec-ngram|--no-ngram)         spec_ngram=0 ;;
      --draft-nvfp4|draft-nvfp4)          draft_nvfp4=1 ;;
      --no-draft-nvfp4)                   draft_nvfp4=0 ;;
      --ctx=32k|--ctx=32768|32k)          ctx=32768 ;;
      --ctx=64k|--ctx=65536|64k)          ctx=65536 ;;
      --ctx=131k|--ctx=128k|--ctx=131072|131k|128k) ctx=131072 ;;
      --ctx=*)
        local cv="${arg#--ctx=}"
        if [[ "$cv" =~ ^[0-9]+$ ]] && [ "$cv" -ge 4096 ] && [ "$cv" -le 262144 ]; then
          ctx="$cv"
        else
          err "알 수 없는 --ctx 값: '${cv}' (사용 가능: 32k | 64k | 131k | 4096..262144)"
          return 2
        fi
        ;;
      --slots=*)
        local sv="${arg#--slots=}"
        if [[ "$sv" =~ ^[1-8]$ ]]; then
          slots="$sv"
        else
          err "알 수 없는 --slots 값: '${sv}' (사용 가능: 1..8, 권장: 1 또는 2)"
          return 2
        fi
        ;;
      --chunk=*)
        local chv="${arg#--chunk=}"
        if [[ "$chv" =~ ^[0-9]+$ ]] && [ "$chv" -ge 128 ] && [ "$chv" -le 2048 ]; then
          chunk="$chv"
        else
          err "알 수 없는 --chunk 값: '${chv}' (사용 가능: 128..2048, 기본: 512)"
          return 2
        fi
        ;;
      --rdma|rdma)                        transport="rdma" ;;
      --tcp|tcp|--no-rdma)                transport="tcp" ;;
      --thinking-budget=*)
        local tbv="${arg#--thinking-budget=}"
        if [[ "$tbv" =~ ^[0-9]+$ ]]; then
          thinking_budget="$tbv"
        else
          err "알 수 없는 --thinking-budget 값: '${tbv}' (0 이상의 정수)"
          return 2
        fi
        ;;
      --reserve-answer=*|--reserve-answer-tokens=*)
        local rav="${arg#*=}"
        if [[ "$rav" =~ ^[0-9]+$ ]]; then
          reserve_answer="$rav"
        else
          err "알 수 없는 --reserve-answer 값: '${rav}' (0 이상의 정수)"
          return 2
        fi
        ;;
      --temp=*)
        local tv="${arg#--temp=}"
        if [[ "$tv" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
          temp="$tv"
        else
          err "알 수 없는 --temp 값: '${tv}' (0 이상의 숫자, 예: 0.0, 0.6)"
          return 2
        fi
        ;;
      --thermal=*)                        thermal_mode="${arg#--thermal=}" ;;
      --balanced|--balanced-120w)         thermal_mode="balanced-120w" ;;
      --thermal|--thermal-on|--boost-140w) thermal_mode="boost-140w" ;;
      --thermal-off|--quiet)              thermal_mode="off" ;;
      --summer|--summer-120w)             thermal_mode="summer-120w" ;;
      --summer-140w|--summer-boost)       thermal_mode="summer-140w" ;;
      "") ;;
      *)
        err "알 수 없는 mistral5 옵션: $arg (사용 가능: [--orig|--ablit] [--mtp|--no-mtp|--draft-k=0..5] [--spec-ngram] [--draft-nvfp4] [--ctx=32k|64k|131k] [--slots=1|2|4] [--chunk=512|1024] [--rdma|--tcp] [--temp=0.0] [--thinking-budget=N] [--reserve-answer=N] [--thermal=off|boost-140w|summer-120w|summer-140w])"
        return 2
        ;;
    esac
  done

  case "$thermal_mode" in
    off|quiet|120w|default|stock|disable|disabled|0) thermal_mode="off" ;;
    balanced|balanced-120w|quiet-120w|mid)           thermal_mode="balanced-120w" ;;
    on|boost|boost-140w|140w|perf|performance|1)     thermal_mode="boost-140w" ;;
    summer|summer-120w|cool|2)                       thermal_mode="summer-120w" ;;
    summer-140w|summer-boost|max|3)                  thermal_mode="summer-140w" ;;
    *) err "알 수 없는 --thermal 모드: '${thermal_mode}'"; return 2 ;;
  esac

  local model_id="mistral5-flash-fitq2"
  local ablit_flag=""
  local v_label="원본 FITQ 2.0 (3.5bpw)"
  if [ "$variant" = "ablit" ]; then
    model_id="mistral5-flash-fitq2-ablit"
    ablit_flag="--ablit ${MISTRAL5_ABLIT_DIR}"
    v_label="비검열 +ablit (3.2MB Rank-1 사이드카)"
  fi

  info "시작 모델: Mistral 5 Flash 422B (NemoChonk) · ${v_label}"
  info "설정: TP=2 | CTX=${ctx} | SLOTS=${slots} | CHUNK=${chunk} | TRANSPORT=${transport^^} | TEMP=${temp} | THINK_BUDGET=${thinking_budget} | RESERVE_ANS=${reserve_answer}"
  info "전력/팬 제어: $([ "$thermal_mode" = "off" ] && echo "OFF (기본 정숙 120W)" || echo "ON (${thermal_mode} — GTR9 Pro 전용)")"

  wait_node0 || return 1

  if [ "$thermal_mode" != "off" ]; then
    if [ ! -x "$THERMAL_CTL_SCRIPT" ]; then
      err "thermal_ctl.sh가 없습니다: $THERMAL_CTL_SCRIPT"
      return 1
    fi
    "$THERMAL_CTL_SCRIPT" preflight || return 1
  fi

  if check_running; then
    warn "이미 클러스터가 실행 중입니다!"
    cmd_status
    echo "모드를 바꾸려면 먼저 '~/llm.sh stop' 을 실행하세요."
    return 1
  fi

  # 1. 양 노드 바이너리 · 모델 디렉토리 확인
  [ -x "$WARPGRID_BIN_R1" ] || { err "node1 warpgrid 바이너리 없음: $WARPGRID_BIN_R1"; return 1; }
  [ -d "$MISTRAL5_MODEL_DIR" ] || { err "node1 Mistral 5 Flash 모델 디렉토리 없음: $MISTRAL5_MODEL_DIR"; return 1; }
  if [ "$variant" = "ablit" ] && [ ! -d "$MISTRAL5_ABLIT_DIR" ]; then
    err "node1 --ablit 사이드카 디렉토리 없음: $MISTRAL5_ABLIT_DIR"
    return 1
  fi
  if ! ssh -n "$NODE0_SSH" "[ -x '${WARPGRID_BIN_R0}' ] && [ -d '${MISTRAL5_MODEL_DIR}' ] && ([ '${variant}' != 'ablit' ] || [ -d '${MISTRAL5_ABLIT_DIR}' ])"; then
    err "node0에 warpgrid 바이너리 또는 Mistral 5 Flash 모델(--ablit 포함)이 없습니다."
    return 1
  fi

  # 2. 10GbE 제어망 및 USB4 Dual-Rail RDMA 페어 자동 감지
  if ! ping -c1 -W2 10.42.0.1 >/dev/null 2>&1; then
    err "10GbE 제어망(10.42.0.1) 응답 없음! 노드 간 이더넷 케이블을 확인하세요."
    return 1
  fi
  local rdma_env_r0="WARPGRID_RDMA=0" rdma_env_r1="WARPGRID_RDMA=0" dev0="tcp" dev1="tcp"
  if [ "$transport" = "rdma" ]; then
    local pair
    pair=$(usb4_find_rdma_dual_pairs "$NODE0_SSH")
    read -r dev0 dev1 <<< "$pair"
    if [ -z "$dev0" ] || [ -z "$dev1" ]; then
      err "양 노드에서 usb4_rdma* 페어를 찾을 수 없습니다! (--tcp 옵션으로 폴백 가능)"
      return 1
    fi
    rdma_env_r0="WARPGRID_RDMA=1 WARPGRID_IB_DEV=${dev0} WARPGRID_IB_GID_IDX=1"
    rdma_env_r1="WARPGRID_RDMA=1 WARPGRID_IB_DEV=${dev1} WARPGRID_IB_GID_IDX=1"
    ok "Dual-Rail USB4-RDMA 자동 매칭 완료 (node0=${dev0} <-> node1=${dev1})"
    show_usb4_speeds
  else
    warn "10GbE TCP RCCL 모드로 기동합니다 (성능 측정/폴백용)."
  fi

  # 3. 양 노드 실가용 메모리 확인 (순수 AR ~89 GiB, MTP ~93 GiB)
  local m1 m0 min_gib=94
  [ "$draft_k" -gt 0 ] 2>/dev/null && min_gib=96
  m1=$(awk '/^MemAvailable:/ {a=$2} /^CmaFree:/ {c=$2} END {u=a-c; if(u<0) u=0; print int(u/1048576)}' /proc/meminfo)
  m0=$(ssh -n "$NODE0_SSH" "awk '/^MemAvailable:/ {a=\$2} /^CmaFree:/ {c=\$2} END {u=a-c; if(u<0) u=0; print int(u/1048576)}' /proc/meminfo")
  echo "  node0 실가용: ${m0} GiB | node1 실가용: ${m1} GiB (최소 필요: ${min_gib} GiB)"
  if [ "$m0" -lt "$min_gib" ] || [ "$m1" -lt "$min_gib" ]; then
    err "실가용 메모리가 부족합니다 (최소 ${min_gib} GiB 이상 필요)."
    return 1
  fi
  ok "메모리 여유 충분 (OOM 안전)"

  # 4. HTTPS 프록시 및 전력/팬 제어 활성화
  ensure_https_proxy
  ok "node0 HTTPS 프록시 대기 완료 (${HTTPS_BASE})"
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    if [ "$thermal_mode" = "off" ]; then
      "$THERMAL_CTL_SCRIPT" off --if-installed
    else
      "$THERMAL_CTL_SCRIPT" set "$thermal_mode" || return 1
    fi
  fi

  # 5. 양 노드 TP=2 기동 (rank 0: node0 HTTP :18080, rank 1: node1 워커)
  local extra_args=""
  [ "$draft_k" -gt 0 ] 2>/dev/null && extra_args="${extra_args} --draft-k ${draft_k}"
  [ "$spec_ngram" = "1" ] && extra_args="${extra_args} --spec-ngram"
  [ "$draft_nvfp4" = "1" ] && extra_args="${extra_args} --draft-nvfp4"
  [ "$thinking_budget" -gt 0 ] 2>/dev/null && extra_args="${extra_args} --default-thinking-budget ${thinking_budget}"
  [ "$reserve_answer" -gt 0 ] 2>/dev/null && extra_args="${extra_args} --reserve-answer-tokens ${reserve_answer}"
  [ "$temp" != "0.0" ] && [ "$temp" != "0" ] && extra_args="${extra_args} --temp ${temp}"

  local mtp_desc="OFF (순수 AR)"
  [ "$draft_k" -gt 0 ] 2>/dev/null && mtp_desc="ON (K=${draft_k}, ngram=${spec_ngram}, nvfp4=${draft_nvfp4})"
  info "node0 (rank 0) · node1 (rank 1) TP=2 기동 중... (170 GiB FITQ 2.0 + MTP=${mtp_desc}, 로딩 약 3~4분 소요)"
  ssh -n "$NODE0_SSH" "rm -f ${MISTRAL5_LOG_R0_REMOTE}; nohup env ${rdma_env_r0} NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=enp198s0 ${WARPGRID_BIN_R0} --model ${MISTRAL5_MODEL_DIR} ${ablit_flag} --served-model-name ${model_id} --host 127.0.0.1 --port 18080 --max-seq-len ${ctx} --max-slots ${slots} --chunk ${chunk} ${extra_args} --tp-size 2 --tp-rank 0 --tp-master ${MISTRAL5_TP_MASTER} > ${MISTRAL5_LOG_R0_REMOTE} 2>&1 < /dev/null &"
  sleep 1
  rm -f "$MISTRAL5_LOG_R1"
  # shellcheck disable=SC2086
  nohup env ${rdma_env_r1} NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=enp198s0 "${WARPGRID_BIN_R1}" \
    --model "${MISTRAL5_MODEL_DIR}" ${ablit_flag} \
    --served-model-name "${model_id}" --host 127.0.0.1 --port 18080 \
    --max-seq-len "${ctx}" --max-slots "${slots}" --chunk "${chunk}" ${extra_args} \
    --tp-size 2 --tp-rank 1 --tp-master "${MISTRAL5_TP_MASTER}" \
    > "${MISTRAL5_LOG_R1}" 2>&1 < /dev/null &
  disown 2>/dev/null || true

  cat > "$MISTRAL5_ACTIVE_ENV" <<EOF
M5_MODEL_ID="${model_id}"
M5_VARIANT="${variant}"
M5_DRAFT_K="${draft_k}"
M5_SPEC_NGRAM="${spec_ngram}"
M5_DRAFT_NVFP4="${draft_nvfp4}"
M5_CTX="${ctx}"
M5_SLOTS="${slots}"
M5_CHUNK="${chunk}"
M5_TRANSPORT="${transport}"
M5_RDMA_DEV0="${dev0}"
M5_RDMA_DEV1="${dev1}"
M5_THINK_BUDGET="${thinking_budget}"
M5_RESERVE_ANSWER="${reserve_answer}"
M5_TEMP="${temp}"
M5_THERMAL="${thermal_mode}"
EOF
  echo "warpgrid" > "$ACTIVE_ENGINE_FILE"
  rm -f "$ACTIVE_FILE"

  # 6. 기동 완료 대기 (최대 420초 — node0 NVMe 로딩 ~245초)
  local waited=0 ready=0
  while [ "$waited" -lt 420 ]; do
    if ssh -n -o ConnectTimeout=3 "$NODE0_SSH" "curl -sS --max-time 2 http://127.0.0.1:18080/v1/models 2>/dev/null | grep -q '\"${model_id}\"'" 2>/dev/null; then
      ready=1
      break
    fi
    if ! pgrep -x warpgrid >/dev/null 2>&1; then
      err "node1 warpgrid 프로세스가 비정상 종료되었습니다! 로그: ${MISTRAL5_LOG_R1}"
      tail -n 20 "$MISTRAL5_LOG_R1" >&2 || true
      ssh -n "$NODE0_SSH" "pkill -x warpgrid 2>/dev/null || true" 2>/dev/null || true
      rm -f "$ACTIVE_ENGINE_FILE" "$MISTRAL5_ACTIVE_ENV"
      [ -x "$THERMAL_CTL_SCRIPT" ] && [ "$thermal_mode" != "off" ] && "$THERMAL_CTL_SCRIPT" off --if-installed || true
      return 1
    fi
    if ! ssh -n -o ConnectTimeout=3 "$NODE0_SSH" "pgrep -x warpgrid >/dev/null 2>&1" 2>/dev/null; then
      err "node0 warpgrid 프로세스가 비정상 종료되었습니다! 로그: node0:~/warpgrid_tp2_r0.log"
      ssh -n "$NODE0_SSH" "tail -n 20 ${MISTRAL5_LOG_R0_REMOTE}" >&2 || true
      pkill -x warpgrid 2>/dev/null || true
      rm -f "$ACTIVE_ENGINE_FILE" "$MISTRAL5_ACTIVE_ENV"
      [ -x "$THERMAL_CTL_SCRIPT" ] && [ "$thermal_mode" != "off" ] && "$THERMAL_CTL_SCRIPT" off --if-installed || true
      return 1
    fi
    if [ $((waited % 30)) -eq 0 ] && [ "$waited" -gt 0 ]; then
      info "가중치 로딩 진행 중... (${waited}초 경과)"
    fi
    sleep 5
    waited=$((waited + 5))
  done

  if [ "$ready" -ne 1 ]; then
    err "420초 내에 Mistral 5 Flash 서버가 준비되지 않았습니다. 잔여 프로세스를 정리합니다."
    ssh -n "$NODE0_SSH" "pkill -x warpgrid 2>/dev/null || true" 2>/dev/null || true
    pkill -x warpgrid 2>/dev/null || true
    rm -f "$ACTIVE_ENGINE_FILE" "$MISTRAL5_ACTIVE_ENV"
    [ -x "$THERMAL_CTL_SCRIPT" ] && [ "$thermal_mode" != "off" ] && "$THERMAL_CTL_SCRIPT" off --if-installed || true
    return 1
  fi

  ok "Mistral 5 Flash TP=2 기동 완료! (${waited}초 소요)"
  ssh -n "$NODE0_SSH" "grep -E 'ablit sidecar|MTP loaded|Direct ibverbs|Loaded 52 blocks' ${MISTRAL5_LOG_R0_REMOTE} | tail -n 5" 2>/dev/null || true

  # 7. HTTPS + API Key 자동 검증
  if [ -f "$KEY_FILE" ]; then
    local api_key models_out
    api_key=$(cat "$KEY_FILE")
    models_out=$(curl -sS --max-time 10 --cacert "$CA_CERT" -H "Authorization: Bearer ${api_key}" "${HTTPS_BASE}/v1/models" || true)
    if python3 -c 'import json,sys; d=json.loads(sys.argv[1]); ids=[m.get("id") for m in d.get("data",[])]; sys.exit(0 if sys.argv[2] in ids else 1)' "$models_out" "$model_id" 2>/dev/null; then
      ok "HTTPS + API Key 검증 성공! (활성 모델: ${model_id})"
    else
      warn "HTTPS /v1/models 응답 확인 필요 (기대: ${model_id}): $models_out"
    fi
  else
    warn "API 키 파일이 없어 HTTPS 검증을 건너뜁니다: ${KEY_FILE}"
  fi
  echo ""
  cmd_info
}

cmd_start() {
  local first_arg="${1:-}"
  case "$first_arg" in
    mistral5|m5|nemochonk|mistral5-flash|--mistral5)
      shift
      cmd_start_mistral5 "$@"
      return $?
      ;;
    deepseek|dsv41|--deepseek)
      shift
      ;;
  esac
  for _a in "$@"; do
    case "$_a" in
      mistral5|m5|nemochonk|mistral5-flash|--mistral5)
        cmd_start_mistral5 "$@"
        return $?
        ;;
    esac
  done

  local variant="stock"
  local is_fitq15=0
  local is_unbound=0
  local profile="524k"
  local thermal_mode="off"
  local index_approx_opt="${INDEX_APPROX:-$DEFAULT_INDEX_APPROX}"
  local index_approx_val="$DEFAULT_INDEX_APPROX"
  local prefill_chunk_opt="${PREFILL_CHUNK:-}"
  local prefill_chunk_val=""
  local cut_in_opt="on"
  local cut_in_tokens="$DEFAULT_CUT_IN_TOKENS"
  local body_limit_mib="$DEFAULT_BODY_LIMIT_MIB"
  local thinking_val="$DEFAULT_THINKING"
  local thinking_budget_opt="$DEFAULT_THINKING_BUDGET"
  local thinking_budget_val="$DEFAULT_THINKING_BUDGET"
  local thinking_budget_mode="$DEFAULT_THINKING_BUDGET_MODE"
  local thinking_budget_auto="$DEFAULT_THINKING_BUDGET_AUTO"
  local freq_penalty="$DEFAULT_FREQUENCY_PENALTY"
  local pres_penalty="$DEFAULT_PRESENCE_PENALTY"
  local rep_penalty="$DEFAULT_REPETITION_PENALTY"
  local penalty_window="$DEFAULT_PENALTY_WINDOW"
  local max_pixels_opt="4g"
  local max_image_pixels="$DEFAULT_MAX_IMAGE_PIXELS"
  local max_tokens_opt=""
  local max_image_tokens="$DEFAULT_MAX_IMAGE_TOKENS"
  local is_fitq2=1
  local conf=""
  local base_conf=""
  local model_id=""
  local desc=""
  local pi_ctx=524288
  local arg

  # 유연한 인자 파싱: 프로필(524k|1m|wide|16k), 가중치(--fitq2|--fitq2-unbound|--stock|--unbound|--fitq15|--fitq15-unbound), 열제어(--thermal=...), 새치기(--cut-in|--no-cut-in) 순서 무관
  for arg in "$@"; do
    case "$arg" in
      --fitq2|--fitq2-325|fitq2|2.0)                   is_fitq2=1; is_fitq15=0 ;;
      --fitq2-stock|fitq2-stock)                       is_fitq2=1; is_fitq15=0; is_unbound=0 ;;
      --fitq2-unbound|--fitq2-325-unbound|fitq2-unbound|2.0-unbound) is_fitq2=1; is_fitq15=0; is_unbound=1 ;;
      --unbound|unbound|u)                             is_unbound=1 ;;
      --stock|stock|s|orig)                            is_unbound=0 ;;
      --fitq10|--fitq10-stock|1.0)                     is_fitq2=0; is_fitq15=0; is_unbound=0 ;;
      --fitq10-unbound|1.0-unbound)                    is_fitq2=0; is_fitq15=0; is_unbound=1 ;;
      --fitq15|--fitq15-pro|--fitq15-stock|fitq15|fitq15-stock|1.5) is_fitq2=0; is_fitq15=1 ;;
      --fitq15-unbound|--fitq15-pro-unbound|fitq15-unbound|1.5-unbound) is_fitq2=0; is_fitq15=1; is_unbound=1 ;;
      524k|default|std|current)                        profile="524k" ;;
      1m|1M|full|max)                                  profile="1m" ;;
      wide|4s|4session|multi)                          profile="wide" ;;
      16k|fast)                                        profile="16k" ;;
      unbound-16k)                                     is_fitq2=0; is_fitq15=0; is_unbound=1; profile="16k" ;;
      stock-16k)                                       is_fitq2=0; is_fitq15=0; is_unbound=0; profile="16k" ;;
      fitq15-16k|fitq15-stock-16k)                     is_fitq2=0; is_fitq15=1; is_unbound=0; profile="16k" ;;
      fitq15-unbound-16k)                              is_fitq2=0; is_fitq15=1; is_unbound=1; profile="16k" ;;
      --thermal=*)                  thermal_mode="${arg#--thermal=}" ;;
      --balanced|--balanced-120w)   thermal_mode="balanced-120w" ;;
      --thermal|--thermal-on|--boost-140w) thermal_mode="boost-140w" ;;
      --thermal-off|--quiet)        thermal_mode="off" ;;
      --summer|--summer-120w)       thermal_mode="summer-120w" ;;
      --summer-140w|--summer-boost) thermal_mode="summer-140w" ;;
      --index-approx=*|--idx-approx=*) index_approx_opt="${arg#*=}" ;;
      --no-index-approx|--exact-index|--index-exact) index_approx_opt="0" ;;
      --prefill-chunk=*|--chunk=*)  prefill_chunk_opt="${arg#*=}" ;;
      --chunk-8k|--prefill-8k)      prefill_chunk_opt="8192" ;;
      --chunk-4k|--prefill-4k)      prefill_chunk_opt="4096" ;;
      --chunk-2k|--prefill-2k)      prefill_chunk_opt="2048" ;;
      --cut-in|--cut-in=on|--cut-in=default) cut_in_opt="on" ;;
      --no-cut-in|--cut-in=off|--cut-in=0|--cut-in-off) cut_in_opt="off" ;;
      --cut-in=*)                   cut_in_opt="${arg#--cut-in=}" ;;
      --body-mib=*)                 body_limit_mib="${arg#--body-mib=}" ;;
      --body-32m)                   body_limit_mib="32" ;;
      --body-128m)                  body_limit_mib="128" ;;
      --body-512m)                  body_limit_mib="512" ;;
      --max-pixels=*)               max_pixels_opt="${arg#--max-pixels=}" ;;
      --max-pixels-128m)            max_pixels_opt="128m" ;;
      --max-pixels-256m)            max_pixels_opt="256m" ;;
      --max-pixels-512m)            max_pixels_opt="512m" ;;
      --max-pixels-1g)              max_pixels_opt="1g" ;;
      --max-pixels-2g)              max_pixels_opt="2g" ;;
      --max-pixels-4g)              max_pixels_opt="4g" ;;
      --image-tokens=*)             max_tokens_opt="${arg#--image-tokens=}" ;;
      --image-tokens-32k)           max_tokens_opt="32k" ;;
      --image-tokens-64k)           max_tokens_opt="64k" ;;
      --image-tokens-96k)           max_tokens_opt="96k" ;;
      --image-tokens-128k)          max_tokens_opt="128k" ;;
      --thinking|--thinking=on|--thinking=1)         thinking_val="1" ;;
      --no-thinking|--thinking=off|--thinking=0)     thinking_val="0" ;;
      --thinking-budget=*)                           thinking_budget_opt="${arg#--thinking-budget=}" ;;
      --thinking-budget-mode=*)                      thinking_budget_mode="${arg#--thinking-budget-mode=}" ;;
      --soft-cut|--thinking-soft)                    thinking_budget_mode="soft" ;;
      --hard-cut|--thinking-hard)                    thinking_budget_mode="hard" ;;
      --thinking-budget-auto|--thinking-budget-auto=1|--thinking-budget-auto=on)   thinking_budget_auto="1" ;;
      --no-thinking-budget-auto|--thinking-budget-auto=0|--thinking-budget-auto=off) thinking_budget_auto="0" ;;
      --freq-penalty=*|--frequency-penalty=*)        freq_penalty="${arg#*=}" ;;
      --pres-penalty=*|--presence-penalty=*)         pres_penalty="${arg#*=}" ;;
      --rep-penalty=*|--repetition-penalty=*)        rep_penalty="${arg#*=}" ;;
      --penalty-window=*)                            penalty_window="${arg#*=}" ;;
      --no-penalty|--no-penalties)                   freq_penalty="0"; pres_penalty="0"; rep_penalty="1.0" ;;
      "") ;;
      *)
        err "알 수 없는 옵션/프로필: $arg (사용 가능: [524k|1m|wide|16k] [--stock|--unbound|--fitq15|--fitq15-unbound] [--thermal=off|boost-140w|summer-120w|summer-140w] [--prefill-chunk=8192|4096|2048|--chunk-8k|--chunk-4k|--chunk-2k] [--index-approx=0..5|off|safe|fast|--no-index-approx] [--thinking|--no-thinking] [--thinking-budget=N] [--thinking-budget-mode=hard|soft|--soft-cut|--hard-cut] [--thinking-budget-auto|--no-thinking-budget-auto] [--freq-penalty=X] [--pres-penalty=X] [--rep-penalty=X] [--penalty-window=N] [--no-penalty] [--cut-in=on|off|토큰수 | --no-cut-in] [--body-mib=32|128] [--image-tokens=64k|96k|128k] [--max-pixels=128m|256m|512m])"
        return 2
        ;;
    esac
  done

  if [ "$is_fitq2" = "1" ] && [ "$is_unbound" = "1" ]; then
    variant="fitq2-unbound"
  elif [ "$is_fitq2" = "1" ]; then
    variant="fitq2"
  elif [ "$is_fitq15" = "1" ] && [ "$is_unbound" = "1" ]; then
    variant="fitq15-unbound"
  elif [ "$is_fitq15" = "1" ]; then
    variant="fitq15"
  elif [ "$is_unbound" = "1" ]; then
    variant="unbound"
  else
    variant="stock"
  fi
  if [ -z "$max_tokens_opt" ]; then
    max_tokens_opt=$([ "$is_fitq2" = "1" ] && echo "32k" || echo "128k")
  fi

  case "${prefill_chunk_opt,,}" in
    ""|default|auto) prefill_chunk_val="" ;;
    8192|8k)         prefill_chunk_val="8192" ;;
    4096|4k)         prefill_chunk_val="4096" ;;
    2048|2k)         prefill_chunk_val="2048" ;;
    *)
      err "알 수 없는 --prefill-chunk 값: '${prefill_chunk_opt}' (사용 가능: 8192|8k [RDMA 기본], 4096|4k, 2048|2k [TCP 기본])"
      return 2
      ;;
  esac

  case "${index_approx_opt,,}" in
    0|off|none|exact|false|no)          index_approx_val="0" ;;
    1|safe|hq|b1)                       index_approx_val="1" ;;
    2|b2-8k)                            index_approx_val="2" ;;
    3|on|default|fast|b2|b2-4k|true|yes|"") index_approx_val="3" ;;
    4|max|b4)                           index_approx_val="4" ;;
    5|hybrid)                           index_approx_val="5" ;;
    *)
      err "알 수 없는 --index-approx 값: '${index_approx_opt}' (사용 가능: 0|off [Exact BF16], 1|safe [B=1->4K], 2 [B=2->8K], 3|fast [B=2->4K 기본], 4 [B=4->8K], 5 [하이브리드])"
      return 2
      ;;
  esac

  if ! [[ "$freq_penalty" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || ! awk -v p="$freq_penalty" 'BEGIN { exit !(p >= -2 && p <= 2) }'; then
    err "알 수 없는 --freq-penalty 값: '${freq_penalty}' (사용 가능: -2.0 ~ 2.0, 권장: 0.15 또는 0)"
    return 2
  fi
  if ! [[ "$pres_penalty" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || ! awk -v p="$pres_penalty" 'BEGIN { exit !(p >= -2 && p <= 2) }'; then
    err "알 수 없는 --pres-penalty 값: '${pres_penalty}' (사용 가능: -2.0 ~ 2.0, 기본: 0)"
    return 2
  fi
  if ! [[ "$rep_penalty" =~ ^[0-9]+(\.[0-9]+)?$ ]] || ! awk -v p="$rep_penalty" 'BEGIN { exit !(p > 0 && p <= 10) }'; then
    err "알 수 없는 --rep-penalty 값: '${rep_penalty}' (사용 가능: (0, 10], 기본: 1.0)"
    return 2
  fi
  if ! [[ "$penalty_window" =~ ^[0-9]{1,4}$ ]] || [ "$((10#$penalty_window))" -gt 4096 ]; then
    err "알 수 없는 --penalty-window 값: '${penalty_window}' (사용 가능: 0..4096, 기본: 128)"
    return 2
  fi
  penalty_window="$((10#$penalty_window))"

  case "$thinking_budget_opt" in
    off|none|unlimited|0|"") thinking_budget_val="0" ;;
    *)
      if [[ "$thinking_budget_opt" =~ ^[0-9]{1,7}$ ]]; then
        thinking_budget_val="$((10#$thinking_budget_opt))"
      else
        err "알 수 없는 --thinking-budget 값: '${thinking_budget_opt}' (사용 가능: 0|off 또는 양의 정수 토큰수, 예: 1024)"
        return 2
      fi
      ;;
  esac
  case "$thinking_budget_mode" in
    hard|soft) ;;
    *)
      err "알 수 없는 --thinking-budget-mode 값: '${thinking_budget_mode}' (사용 가능: hard | soft)"
      return 2
      ;;
  esac

  if ! max_image_pixels=$(parse_max_pixels "$max_pixels_opt"); then
    err "알 수 없는 --max-pixels 값: '${max_pixels_opt}' (사용 가능: 128m | 256m | 512m | 1048576..4294967296)"
    return 2
  fi
  if ! max_image_tokens=$(parse_max_image_tokens "$max_tokens_opt"); then
    err "알 수 없는 --image-tokens 값: '${max_tokens_opt}' (사용 가능: 64k | 96k | 128k | 1024..131072)"
    return 2
  fi

  if ! [[ "$body_limit_mib" =~ ^[0-9]{1,4}$ ]] || [ "$((10#$body_limit_mib))" -lt 1 ] || [ "$((10#$body_limit_mib))" -gt 1024 ]; then
    err "알 수 없는 --body-mib 값: '${body_limit_mib}' (사용 가능: 1~1024 MiB, 권장: 32 또는 128)"
    return 2
  fi
  body_limit_mib="$((10#$body_limit_mib))"

  # FILL_CUT_IN 정규화 및 검증
  case "$cut_in_opt" in
    on|default|true|yes) cut_in_tokens="$DEFAULT_CUT_IN_TOKENS" ;;
    off|false|no|0)      cut_in_tokens="0" ;;
    *)
      if [[ "$cut_in_opt" =~ ^[0-9]{1,7}$ ]] && [ "$cut_in_opt" -gt 0 ]; then
        cut_in_tokens="$((10#$cut_in_opt))"
      else
        err "알 수 없는 --cut-in 값: '${cut_in_opt}' (사용 가능: on | off | 양의 정수 토큰수, 예: 8192)"
        return 2
      fi
      ;;
  esac

  # 열 제어 모드 정규화 및 사전 검증 (ON 시 Beelink GTR9 Pro 전용 필터링 강제)
  case "$thermal_mode" in
    off|quiet|120w|default|stock|disable|disabled|0) thermal_mode="off" ;;
    balanced|balanced-120w|quiet-120w|mid)           thermal_mode="balanced-120w" ;;
    on|boost|boost-140w|140w|perf|performance|1)     thermal_mode="boost-140w" ;;
    summer|summer-120w|cool|2)                       thermal_mode="summer-120w" ;;
    summer-140w|summer-boost|max|3)                  thermal_mode="summer-140w" ;;
    *)
      err "알 수 없는 --thermal 모드: '${thermal_mode}' (사용 가능: off | balanced-120w | boost-140w | summer-120w | summer-140w)"
      return 2
      ;;
  esac

  local v_label suffix sidecar_tag=""
  case "$variant" in
    fitq2)
      base_conf="$CONF_FITQ2_STOCK"
      model_id="dsv41-fitq2-325"
      v_label="Pure FITQ 2.0 (3.25bpw) Stock + fq2 MTP"
      suffix="-fitq2"
      ;;
    fitq2-unbound)
      base_conf="$CONF_FITQ2_UNBOUND"
      model_id="dsv41-fitq2-325-unbound"
      v_label="Pure FITQ 2.0 (3.25bpw) 비검열 Unbound v2 + fq2 MTP"
      suffix="-fitq2-unbound"
      ;;
    unbound)
      base_conf="$CONF_UNBOUND"
      model_id="dsv41-fitq-unbound"
      v_label="FITQ 1.0 비검열 Unbound v2"
      suffix="-unbound"
      ;;
    fitq15)
      base_conf="$CONF_STOCK"
      model_id="dsv41-fitq15"
      v_label="FITQ 1.5 Pro Apex Stock (1.0+2.0 혼합)"
      suffix="-fitq15"
      sidecar_tag="$FITQ15_SIDECAR_TAG"
      ;;
    fitq15-unbound)
      base_conf="$CONF_STOCK"
      model_id="dsv41-fitq15-unbound"
      v_label="FITQ 1.5 Pro Apex Unbound v2 (1.0+2.0 혼합 · 비검열)"
      suffix="-fitq15-unbound"
      sidecar_tag="$FITQ15_UNBOUND_SIDECAR_TAG"
      ;;
    *)
      base_conf="$CONF_STOCK"
      model_id="dsv41-fitq"
      v_label="FITQ 1.0 원본 Stock"
      suffix=""
      ;;
  esac

  local conf_prefix
  conf_prefix=$([ "$is_fitq2" = "1" ] && echo "fitq2-325" || echo "fitq1214-dspark")
  if [ "$profile" = "16k" ]; then
    local src_16k
    if [ "$is_fitq2" = "1" ]; then
      src_16k="$base_conf"
    else
      src_16k=$([ "$variant" = "unbound" ] && echo "$CONF_UNBOUND_16K" || echo "$CONF_STOCK_16K")
    fi
    [ -f "$src_16k" ] || { err "기본 설정 파일이 없습니다: $src_16k"; return 1; }
    conf="${CONF_DIR}/${conf_prefix}-16k-active${suffix}.conf"
    build_profile_conf "$src_16k" "16k" "$conf" "$is_fitq2" || return 1
    desc="${v_label} · 16K 빠른 테스트"
    pi_ctx=16384
  else
    [ -f "$base_conf" ] || { err "기본 설정 파일이 없습니다: $base_conf"; return 1; }
    local img_k="$((max_image_tokens / 1024))K"
    case "$profile" in
      524k)
        conf="${CONF_DIR}/${conf_prefix}-524k-active${suffix}.conf"
        build_profile_conf "$base_conf" "524k" "$conf" "$is_fitq2" || return 1
        desc="${v_label} · 524K 기본 (524K / 1M 풀 / 4동시성 / 이미지 ${img_k} / 캐시 $([ "$is_fitq2" = "1" ] && echo "1.0G+64G" || echo "0.5G"))"
        pi_ctx=524288
        ;;
      1m)
        conf="${CONF_DIR}/${conf_prefix}-1m-active${suffix}.conf"
        build_profile_conf "$base_conf" "1m" "$conf" "$is_fitq2" || return 1
        desc="${v_label} · 1M 풀스펙 (1M / 2M 풀 / 4동시성 / 이미지 ${img_k} / 캐시 0.5G)"
        pi_ctx=1046528
        ;;
      wide)
        conf="${CONF_DIR}/${conf_prefix}-wide-active${suffix}.conf"
        build_profile_conf "$base_conf" "wide" "$conf" "$is_fitq2" || return 1
        desc="${v_label} · 넓게 4세션 (524K / 2M 풀 / 3~4명 최적화 / 이미지 ${img_k})"
        pi_ctx=524288
        ;;
    esac
  fi

  if [ -n "$sidecar_tag" ]; then
    upsert_conf_key "$conf" "SERVE_NAME" "$model_id"
    upsert_conf_key "$conf" "WEIGHT_OVERRIDE" "'\$HOME/fitq15_sidecars/rank\${RANK}of2-${sidecar_tag}.bin'"
  fi

  [ -f "$conf" ] || { err "설정 파일이 없습니다: $conf"; return 1; }
  local first_light
  first_light=$(resolve_first_light "$conf")
  [ -x "$first_light" ] || { err "first_light.sh가 없습니다: $first_light"; return 1; }

  info "시작 모드: ${desc}"
  info "전력/팬 제어: $([ "$thermal_mode" = "off" ] && echo "OFF (기본 정숙 120W)" || echo "ON (${thermal_mode} — GTR9 Pro 전용)")"
  local idx_desc
  case "$index_approx_val" in
    0) idx_desc="OFF (Exact BF16 — 0-bit 정확)" ;;
    1) idx_desc="Mode 1 (B=1→4K IU4 · 최고정밀)" ;;
    2) idx_desc="Mode 2 (B=2→8K IU4)" ;;
    3) idx_desc="Mode 3 (B=2→4K IU4 · 기본 파레토 최적, 384K +7%)" ;;
    4) idx_desc="Mode 4 (B=4→8K IU4 · 초고속)" ;;
    5) idx_desc="Mode 5 (L2:B1→4K + L8/14:B2→8K 하이브리드)" ;;
  esac
  info "64K+ 근사 인덱서: ${idx_desc} (--index-approx=0..5 변경 가능)"
  if [ "$cut_in_tokens" -gt 0 ]; then
    info "짧은 요청 새치기: ON (인터럽트 방식 · 단독 시 오버헤드 0% · <=${cut_in_tokens} 신규토큰 · 교대 ${DEFAULT_CUT_IN_SLICE_MS}ms)"
  else
    info "짧은 요청 새치기: OFF (새치기 비활성화)"
  fi
  info "기본 Thinking: $([ "$thinking_val" = "1" ] && echo "ON (미지정 요청도 추론 활성)" || echo "OFF (미지정 요청은 바로 응답 · 요청에서 reasoning_effort 지정 시 자동 추론)")"
  if [ "$thinking_budget_val" -gt 0 ]; then
    info "Thinking 예산: ${thinking_budget_val} 토큰 · 모드=${thinking_budget_mode} · 자동 안전컷=$([ "$thinking_budget_auto" = "1" ] && echo "ON (max_tokens 여유 자동 확보)" || echo "OFF")"
  else
    info "Thinking 예산: 요청별 지정 · 모드=${thinking_budget_mode} · 자동 안전컷=$([ "$thinking_budget_auto" = "1" ] && echo "ON (미지정 시 max_tokens 여유 최대 2048t 확보 후 자동 컷)" || echo "OFF")"
  fi
  local pen_desc="OFF (--freq-penalty=0.15 로 활성화 가능)"
  if awk -v f="$freq_penalty" -v p="$pres_penalty" -v r="$rep_penalty" 'BEGIN { exit !(f != 0 || p != 0 || r != 1) }'; then
    pen_desc="freq=${freq_penalty}, pres=${pres_penalty}, rep=${rep_penalty} (window=${penalty_window}, --no-penalty 로 비활성화 가능)"
  fi
  info "반복 루프 방지: LoopGuard ON (사고 128t / 답변 192t 컷) · 패널티 ${pen_desc}"
  info "HTTP 요청 본문 상한: ${body_limit_mib} MiB (--body-mib=32|128|512 변경 가능)"
  if [ "$profile" != "16k" ]; then
    info "비전 스트리밍: img_buf 윈도우 ${max_image_tokens} 토큰 ($((max_image_tokens / 1024))K, 컨텍스트 내 누적 이미지 무제한 스트리밍) · 누적 픽셀 $((max_image_pixels / 1048576)) Mi | IMAGE_MEMO=${DEFAULT_IMAGE_MEMO} | ViT 행 캐시=${DEFAULT_IMAGE_ROWS_CACHE_MIB} MiB | 인코더 RAM 예산=${DEFAULT_IMAGE_ROWS_BUDGET_MIB} MiB"
  fi
  wait_node0 || return 1

  # FITQ 1.5 Pro Apex (Stock/Unbound) 선택 시 양 노드 사이드카 존재 여부 사전 확인 (Base FITQ 1.0 무수정 유지)
  if [ -n "$sidecar_tag" ]; then
    local sc1="${FITQ15_SIDECAR_DIR}/rank1of2-${sidecar_tag}.bin"
    local sc0_rel="fitq15_sidecars/rank0of2-${sidecar_tag}.bin"
    [ -f "$sc1" ] || { err "node1 FITQ 1.5 사이드카가 없습니다: $sc1"; return 1; }
    ssh -n "$NODE0_SSH" "[ -f \"\$HOME/${sc0_rel}\" ]" || { err "node0 FITQ 1.5 사이드카가 없습니다: ~/${sc0_rel}"; return 1; }
    local sc_sz
    sc_sz=$(du -h "$sc1" | awk '{print $1}')
    ok "${v_label} 사이드카 확인 완료 (node0/node1 각 ${sc_sz}, Base FITQ 1.0 무수정)"
  fi

  # 0. 동적 전력/팬 제어 ON 요청 시 Beelink GTR9 Pro 하드웨어 필터링 + 데몬 준비 사전 검증
  if [ "$thermal_mode" != "off" ]; then
    if [ ! -x "$THERMAL_CTL_SCRIPT" ]; then
      err "thermal_ctl.sh가 없습니다: $THERMAL_CTL_SCRIPT"
      return 1
    fi
    "$THERMAL_CTL_SCRIPT" preflight || return 1
  fi

  if check_running; then
    warn "이미 클러스터가 실행 중입니다!"
    cmd_status
    echo "모드를 바꾸려면 먼저 '~/llm.sh stop' 을 실행하세요."
    return 1
  fi

  apply_cut_in_to_conf "$conf" "$cut_in_tokens" "$body_limit_mib" "$max_image_pixels" "$max_image_tokens" "$thinking_val" "$thinking_budget_val" "$thinking_budget_mode" "$thinking_budget_auto" "$freq_penalty" "$pres_penalty" "$rep_penalty" "$penalty_window" "$index_approx_val"

  # 1. USB4 링크 확인 (RDMA / TCP 자동 감지 및 설정 정합)
  local tr_mode
  tr_mode=$(detect_transport)
  info "USB4 직결 링크 확인 중... (감지 모드: ${tr_mode^^})"
  if [ "$tr_mode" = "rdma" ]; then
    if ! ping -c1 -W2 10.42.0.1 >/dev/null 2>&1; then
      err "RDMA 제어망 10GbE (10.42.0.1) 응답 없음! 노드 간 직결 이더넷 케이블을 확인하세요."
      return 1
    fi
    local pair dev0 dev1
    pair=$(find_rdma_pair)
    read -r dev0 dev1 <<< "$pair"
    if [ -z "$dev0" ] || [ -z "$dev1" ]; then
      err "양 노드에서 usb4_rdma* 페어를 찾을 수 없습니다! USB4 케이블 및 thunderbolt_ibverbs 모듈을 확인하세요."
      return 1
    fi
    apply_transport_to_conf "$conf" "rdma" "$dev0" "$dev1" "$prefill_chunk_val"
    local eff_chunk="${prefill_chunk_val:-$DEFAULT_PREFILL_CHUNK_RDMA}"
    local eff_direct=$([ "$eff_chunk" = "8192" ] && echo "163840" || echo "81920")
    ok "USB4-over-RDMA 정상 (제어망 10.42.0.1, 페어 node0=${dev0} <-> node1=${dev1} | PREFILL_CHUNK=${eff_chunk}, COLL_SLOT_KIB=4352, COLL_DIRECT_KIB=${eff_direct})"
  elif [ "$tr_mode" = "tcp" ]; then
    if ! ping -c1 -W2 10.40.0.1 >/dev/null 2>&1; then
      err "thunderbolt0 (10.40.0.1) 응답 없음! USB4 케이블 연결 및 'sudo gtr9-usb4-h2h apply'를 확인하세요."
      return 1
    fi
    if ! ping -c1 -W2 10.40.1.1 >/dev/null 2>&1; then
      warn "thunderbolt1 (10.40.1.1) 미응답 — 단일 링크 상태일 수 있습니다 (케이블 확인 권장)."
    else
      ok "USB4 듀얼 TCP 링크(10.40.0.1 / 10.40.1.1) 정상"
    fi
    apply_transport_to_conf "$conf" "tcp" "" "" "$prefill_chunk_val"
  else
    err "USB4 RDMA(usb4_rdma*)와 TCP(thunderbolt0) 모두 감지되지 않았습니다! 케이블 및 드라이버를 확인하세요."
    return 1
  fi
  show_usb4_speeds

  # 2. H2H 상태 확인 (미적용 시 경고)
  if [ ! -f /run/gtr9-usb4-h2h.applied ] || ! ssh "$NODE0_SSH" "[ -f /run/gtr9-usb4-h2h.applied ]"; then
    warn "일부 노드에 USB4 H2H가 아직 적용되지 않았습니다."
    warn "최대 대역폭을 위해 필요 시 양 노드에서 'sudo gtr9-usb4-h2h apply'를 실행하세요. (기동은 계속 진행)"
  fi

  # 3. OOM 방지: 양 노드 실가용 RAM 체크 (serve_lib.sh의 PEAK_GIB + 8 기준과 일치)
  info "양 노드 실가용 메모리 확인 중 (OOM 방지)..."
  local m1 m0 peak_gib min_gib
  peak_gib=$(awk -F= '/^PEAK_GIB=/{print $2; exit}' "$conf")
  [[ "${peak_gib:-}" =~ ^[0-9]+$ ]] || peak_gib=108
  min_gib=$((peak_gib + 8))
  m1=$(awk '/^MemAvailable:/ {a=$2} /^CmaFree:/ {c=$2} END {u=a-c; if(u<0) u=0; print int(u/1048576)}' /proc/meminfo)
  m0=$(ssh "$NODE0_SSH" "awk '/^MemAvailable:/ {a=\$2} /^CmaFree:/ {c=\$2} END {u=a-c; if(u<0) u=0; print int(u/1048576)}' /proc/meminfo")
  echo "  node0 실가용: ${m0} GiB | node1 실가용: ${m1} GiB (필요: ${min_gib} GiB = PEAK ${peak_gib} + 8)"
  if [ "$m0" -lt "$min_gib" ] || [ "$m1" -lt "$min_gib" ]; then
    err "실가용 메모리가 부족합니다 (최소 ${min_gib} GiB 이상 필요). 다른 메모리 점유 프로세스를 종료하세요."
    return 1
  fi
  ok "메모리 여유 충분 (OOM 안전)"

  # 4. 설정 파일 node0 동기화 및 HTTPS 프록시 기동 보장
  ssh "$NODE0_SSH" "mkdir -p ~/tfp/run/conf"
  scp -q "$conf" "${NODE0_SSH}:~/tfp/run/conf/$(basename "$conf")"
  ensure_https_proxy
  ok "node0 HTTPS 프록시 대기 완료 (${HTTPS_BASE})"

  # 5. 동적 전력/팬 제어 적용 (OFF: 설치된 경우 정숙 복원 / ON: GTR9 Pro 검증 후 활성화)
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    if [ "$thermal_mode" = "off" ]; then
      "$THERMAL_CTL_SCRIPT" off --if-installed
    else
      "$THERMAL_CTL_SCRIPT" set "$thermal_mode" || return 1
    fi
  fi

  # 6. 2노드 클러스터 기동 (~90~110초 소요)
  info "2노드 클러스터 기동 중... (가중치 로딩 약 90~110초 소요, 잠시만 기다려 주세요)"
  sync_pi_models_context "$pi_ctx"
  echo "$conf" > "$ACTIVE_FILE"
  echo "strixfold" > "$ACTIVE_ENGINE_FILE"
  rm -f "$MISTRAL5_ACTIVE_ENV"
  if ! TF_SERVE_CONF="$conf" "$first_light" up; then
    err "클러스터 기동에 실패했습니다. ACTIVE 상태와 전력/팬 설정을 복원합니다."
    rm -f "$ACTIVE_FILE" "$ACTIVE_ENGINE_FILE"
    if [ -x "$THERMAL_CTL_SCRIPT" ] && [ "$thermal_mode" != "off" ]; then
      "$THERMAL_CTL_SCRIPT" off --if-installed || true
    fi
    return 1
  fi

  # 7. HTTPS + API Key 자동 검증 (정확한 model ID 일치 확인)
  if [ -f "$KEY_FILE" ]; then
    local api_key
    api_key=$(cat "$KEY_FILE")
    local models_out
    models_out=$(curl -sS --max-time 10 --cacert "$CA_CERT" -H "Authorization: Bearer ${api_key}" "${HTTPS_BASE}/v1/models" || true)
    if python3 -c 'import json,sys; d=json.loads(sys.argv[1]); ids=[m.get("id") for m in d.get("data",[])]; sys.exit(0 if sys.argv[2] in ids else 1)' "$models_out" "$model_id" 2>/dev/null; then
      ok "HTTPS + API Key 검증 성공! (활성 모델: ${model_id})"
    else
      warn "HTTPS /v1/models 응답 확인 필요 (기대: ${model_id}): $models_out"
    fi
  else
    warn "API 키 파일이 없어 HTTPS 검증을 건너뜁니다: ${KEY_FILE}"
  fi
  echo ""
  cmd_info
}

cmd_stop() {
  wait_node0
  info "클러스터 안전 종료 중..."
  # 1. WarpGrid (Mistral 5 Flash) 종료
  if check_running_warpgrid || [ "$(cat "$ACTIVE_ENGINE_FILE" 2>/dev/null || true)" = "warpgrid" ]; then
    ssh -n "$NODE0_SSH" "pkill -x warpgrid 2>/dev/null || true" 2>/dev/null || true
    pkill -x warpgrid 2>/dev/null || true
    sleep 2
    ssh -n "$NODE0_SSH" "pkill -9 -x warpgrid 2>/dev/null || true" 2>/dev/null || true
    pkill -9 -x warpgrid 2>/dev/null || true
  fi
  # 2. StrixFold (DeepSeek) 종료
  if check_running_strixfold || [ -f "$ACTIVE_FILE" ]; then
    local conf="$CONF_FITQ2_UNBOUND"
    [ -f "$conf" ] || conf="$CONF_UNBOUND"
    if [ -f "$ACTIVE_FILE" ] && [ -f "$(cat "$ACTIVE_FILE")" ]; then
      conf=$(cat "$ACTIVE_FILE")
    fi
    local stop_first_light
    stop_first_light=$(resolve_first_light "$conf")
    TF_SERVE_CONF="$conf" "$stop_first_light" down || true
  fi
  rm -f "$ACTIVE_FILE" "$ACTIVE_ENGINE_FILE" "$MISTRAL5_ACTIVE_ENV"
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    "$THERMAL_CTL_SCRIPT" off --if-installed || true
  fi
  ok "클러스터 종료 완료 (HTTPS 프록시는 대기 상태로 유지, 전력/팬 기본 정숙 복원)"
  cmd_status
}

cmd_test() {
  [ -f "$KEY_FILE" ] || { err "API 키 파일 없음: $KEY_FILE"; return 1; }
  local api_key
  api_key=$(cat "$KEY_FILE")

  info "1) 무인증 요청 차단 확인 (401 기대)..."
  local code_unauth
  code_unauth=$(curl -sS --max-time 10 --cacert "$CA_CERT" -o /dev/null -w "%{http_code}" "${HTTPS_BASE}/v1/models" || echo "000")
  if [ "$code_unauth" = "401" ]; then
    ok "무인증 차단 정상 (HTTP 401)"
  else
    err "무인증 차단 실패! HTTP ${code_unauth}"
    return 1
  fi

  info "2) 인증 후 /v1/models 조회..."
  local mjson model_id
  mjson=$(curl -sS --max-time 10 --cacert "$CA_CERT" -H "Authorization: Bearer ${api_key}" "${HTTPS_BASE}/v1/models" || true)
  model_id=$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["data"][0]["id"])' "$mjson" 2>/dev/null || true)
  if [ -z "$model_id" ]; then
    err "모델 목록 조회 실패 (서버가 켜져 있는지 확인하세요): $mjson"
    return 1
  fi
  ok "활성 모델 확인: ${model_id}"

  info "3) HTTPS 스트리밍 채팅 응답 테스트..."
  curl -sS -N --max-time 60 --cacert "$CA_CERT" \
    -H "Authorization: Bearer ${api_key}" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${model_id}\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":512,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in Korean in one short sentence.\"}]}" \
    "${HTTPS_BASE}/v1/chat/completions" | python3 -c '
import sys, json
txt = []
rtxt = []
usage = None
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("data: "): continue
    data = line[6:]
    if data == "[DONE]": break
    obj = json.loads(data)
    if obj.get("usage"): usage = obj["usage"]
    for ch in obj.get("choices", []):
        d = ch.get("delta", {})
        rc = d.get("reasoning_content") or d.get("reasoning")
        if rc: rtxt.append(rc)
        if d.get("content"): txt.append(d["content"])
if rtxt:
    print("  추론: ON (%d chars)" % len("".join(rtxt)))
else:
    print("  추론: OFF")
print("  응답:", "".join(txt).strip())
if usage: print("  토큰:", usage)
'
  ok "실시간 HTTPS 스트리밍 테스트 통과!"
}

menu_status_summary() {
  local run_str="중지됨 (유휴)"
  local eng
  eng=$(detect_active_engine)
  if [ "$eng" = "warpgrid" ]; then
    if [ -f "$MISTRAL5_ACTIVE_ENV" ]; then
      # shellcheck disable=SC1090
      source "$MISTRAL5_ACTIVE_ENV"
      local m5v
      m5v=$([ "${M5_VARIANT:-orig}" = "ablit" ] && echo "비검열 +ablit" || echo "원본 FITQ2")
      run_str="${c_green}실행 중${c_reset} [Mistral 5 Flash · ${m5v} · $(( ${M5_CTX:-32768} / 1024 ))K · ${M5_TRANSPORT^^} · ${M5_MODEL_ID:-mistral5-flash-fitq2}]"
    else
      run_str="${c_green}실행 중${c_reset} [Mistral 5 Flash · WarpGrid TP=2]"
    fi
  elif [ "$eng" = "strixfold" ]; then
    if [ -f "$ACTIVE_FILE" ] && [ -f "$(cat "$ACTIVE_FILE")" ]; then
      local ac mname ctx pool var_tag prof_tag
      ac=$(cat "$ACTIVE_FILE")
      mname=$(awk -F= '/^SERVE_NAME=/{print $2}' "$ac")
      ctx=$(awk -F= '/^CONTEXT=/{print $2}' "$ac")
      pool=$(awk -F= '/^POOL=/{print $2}' "$ac")
      if echo "$ac" | grep -q "fitq2.*unbound"; then var_tag="Pure FITQ 2.0 Unbound"
      elif echo "$ac" | grep -q "fitq2"; then var_tag="Pure FITQ 2.0 Stock"
      elif echo "$ac" | grep -q "fitq15-unbound"; then var_tag="FITQ 1.5 Pro Unbound"
      elif echo "$ac" | grep -q "fitq15"; then var_tag="FITQ 1.5 Pro Stock"
      elif echo "$ac" | grep -q "unbound"; then var_tag="FITQ 1.0 Unbound"
      else var_tag="FITQ 1.0 Stock"
      fi
      if [ "${ctx:-0}" -ge 1000000 ]; then prof_tag="1M"
      elif [ "${pool:-0}" -ge 2000000 ]; then prof_tag="wide(4세션)"
      elif [ "${ctx:-0}" -le 32768 ]; then prof_tag="16K"
      else prof_tag="524K"
      fi
      run_str="${c_green}실행 중${c_reset} [${var_tag} · ${prof_tag} · ${mname:-?}]"
    else
      run_str="${c_green}실행 중${c_reset}"
    fi
  fi

  local tr_mode loc_ok40=0 iommu_str
  tr_mode=$(detect_transport)
  for d in /sys/bus/thunderbolt/devices/*-*; do
    [ -f "$d/rx_speed" ] || continue
    if [ "$(cat "$d/rx_speed" 2>/dev/null)" = "20.0 Gb/s" ] && [ "$(cat "$d/rx_lanes" 2>/dev/null)" = "2" ] && \
       [ "$(cat "$d/tx_speed" 2>/dev/null)" = "20.0 Gb/s" ] && [ "$(cat "$d/tx_lanes" 2>/dev/null)" = "2" ]; then
      loc_ok40=$((loc_ok40 + 1))
    fi
  done
  iommu_str=$(grep -qw 'amd_iommu=off' /proc/cmdline && echo "amd_iommu=off" || echo "iommu=on")

  echo -e "  현재 상태 : ${run_str}"
  echo -e "  node0 IP  : ${NODE0_LAN_IP} (SSH: ${NODE0_SSH})"
  echo -e "  USB4 링크 : ${tr_mode^^} | 40G 링크 ${loc_ok40}/2 | ${iommu_str}"
  if [ -x "$THERMAL_CTL_SCRIPT" ]; then
    echo -e "  전력/팬   : $("$THERMAL_CTL_SCRIPT" brief 2>/dev/null || echo '확인 불가')"
  fi
  if [ "$loc_ok40" -lt 2 ]; then
    warn "USB4 링크가 정상 40G + 40G (80 Gbps) 상태가 아닙니다! (케이블 불량/접촉 이슈 또는 HW 점검 필요)"
  fi
  if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)" = "no" ]; then
    warn "node1 systemd Linger=no 상태입니다 — 모든 SSH/PuTTY 종료 시 서버가 꺼질 수 있습니다: sudo loginctl enable-linger $USER"
  fi
}

menu_start_deepseek() {
  echo ""
  echo "  [시작 2/3] DeepSeek-V4.1-Flash 가중치 선택:"
  echo "    1) Pure FITQ 2.0 (3.25bpw) Stock   (dsv41-fitq2-325 · fq2 MTP · 1M 풀 + 1G/64G 캐시) [기본]"
  echo "    2) Pure FITQ 2.0 (3.25bpw) Unbound (dsv41-fitq2-325-unbound · 비검열 Unbound v2)"
  echo "    3) FITQ 1.5 Pro Apex Stock         (dsv41-fitq15 · 1.0+2.0 혼합)"
  echo "    4) FITQ 1.5 Pro Apex Unbound       (dsv41-fitq15-unbound · 1.0+2.0 혼합 · 비검열)"
  echo "    5) FITQ 1.0 원본 Stock             (dsv41-fitq · 레거시)"
  echo "    6) FITQ 1.0 비검열 Unbound v2      (dsv41-fitq-unbound · 레거시)"
  echo "    0) 돌아가기"
  local vchoice variant
  read -r -p "  가중치 선택 [1-6, 기본 1]: " vchoice || return 0
  vchoice="${vchoice:-1}"
  case "$vchoice" in
    1|2.0|fitq2|fitq2-stock)           variant="fitq2" ;;
    2|2.0u|fitq2-unbound|2.0-unbound)  variant="fitq2-unbound" ;;
    3|1.5|fitq15|fitq15-stock)         variant="fitq15" ;;
    4|1.5u|fitq15-unbound|1.5-unbound) variant="fitq15-unbound" ;;
    5|s|stock)                         variant="fitq10-stock" ;;
    6|u|unbound)                       variant="fitq10-unbound" ;;
    0|q|c)                             return 0 ;;
    *) warn "잘못된 선택입니다: $vchoice"; return 0 ;;
  esac

  echo ""
  echo "  [시작 3/3] 컨텍스트 · 세션 프로필 선택 (${variant}):"
  echo "    1) wide (넓게 4세션)  — 524K / 2M 풀 · Vision · 캐시 0.5G(FITQ2)/1.0G [기본]"
  echo "    2) 524k (524K 기본)   — 524K / 1M 풀 · Vision · 여유 RAM 최대"
  echo "    3) 1m   (1M 풀스펙)   — 1M   / 2M 풀 · Vision · 초장문 단일 세션"
  echo "    4) 16k  (빠른 테스트) — 16K  / 16K   · 텍스트 전용"
  echo "    0) 돌아가기"
  local pfchoice prof
  read -r -p "  프로필 선택 [1-4, 기본 1(wide)]: " pfchoice || return 0
  pfchoice="${pfchoice:-1}"
  case "$pfchoice" in
    1|wide|w)   prof="wide" ;;
    2|524k|5)   prof="524k" ;;
    3|1m|1M)    prof="1m" ;;
    4|16k|fast) prof="16k" ;;
    0|q|c)      return 0 ;;
    *) warn "잘못된 선택입니다: $pfchoice"; return 0 ;;
  esac

  local tmode="off" cut_in_arg="on" body_arg="512"
  local th_args=("--no-thinking")
  local img_tok_arg
  img_tok_arg=$([[ "$variant" == fitq2* ]] && echo "32k" || echo "128k")
  local px_arg="4g"
  local idx_arg="3" chunk_arg="8192"

  echo ""
  echo "  실행 옵션 (${variant} · ${prof}):"
  echo "    1) 기본 권장값으로 바로 시작 (120W · 청크 8K · 인덱서 Mode 3 · 새치기 ON · Thinking OFF · 512MiB · 비전 스트리밍) [기본]"
  echo "    2) 세부 옵션 직접 조정 (전력/팬 · 청크 · 인덱서 · Thinking · 새치기 · 이미지 · 본문 상한)"
  echo "    0) 돌아가기"
  local optchoice
  read -r -p "  옵션 선택 [1-2, 기본 1(바로 시작)]: " optchoice || return 0
  optchoice="${optchoice:-1}"
  case "$optchoice" in
    1|fast|go|y|Y) ;;
    2|custom|c)
      echo ""
      echo "  전력/팬 동적 제어 선택 (Beelink GTR9 Pro 전용 — 타 보드 선택 시 오류):"
      echo "    1) OFF           — 기본 정숙 (120W + BIOS 자동 팬)                     [기본]"
      echo "    2) balanced-120w — 저소음 선형 팬 (유휴 정숙 ↔ 부하 시 120W ~2200-2500 RPM)"
      echo "    3) boost-140w    — 140W 프리필 부스트 (유휴 정숙 ↔ 부하 시 140W + 능동 팬)"
      echo "    4) summer-120w   — 여름 냉각 120W    (유휴 정숙 ↔ 부하/고온 시 120W + 강력 팬)"
      echo "    5) summer-140w   — 여름 + 140W 부스트 (유휴 정숙 ↔ 부하 시 140W + 강력 팬)"
      echo "    0) 취소"
      local tchoice
      read -r -p "  전력/팬 선택 [1-5, 기본 1(OFF)]: " tchoice || return 0
      tchoice="${tchoice:-1}"
      case "$tchoice" in
        1|off|quiet)         tmode="off" ;;
        2|balanced)          tmode="balanced-120w" ;;
        3|on|boost)          tmode="boost-140w" ;;
        4|summer)            tmode="summer-120w" ;;
        5|summer-boost|max)  tmode="summer-140w" ;;
        0|q)                 return 0 ;;
        *) warn "잘못된 선택입니다: $tchoice"; return 0 ;;
      esac

      if [ "$tmode" != "off" ]; then
        if [ ! -x "$THERMAL_CTL_SCRIPT" ] || ! "$THERMAL_CTL_SCRIPT" preflight; then
          err "전력/팬 동적 제어(${tmode})를 활성화할 수 없습니다 (Beelink GTR9 Pro 전용 · 데몬 설치 필요)."
          return 0
        fi
      fi

      echo ""
      echo "  프리필 청크 크기 (RDMA 기준 — 콤팩트 슬랩 4352 KiB + Direct zero-copy 자동 맞춤):"
      echo "    1) 8192 (8K · 2x4096 split-zip · 최고 속도 2,400+ tok/s)         [기본]"
      echo "    2) 4096 (4K · 2x2048 split-zip · 다중세션 끼어들기 반응 우선 ~1.8s)"
      echo "    3) 2048 (2K · 최소 메모리/지터)"
      echo "    0) 취소"
      local chchoice
      read -r -p "  프리필 청크 선택 [1-3, 기본 1(8192)]: " chchoice || return 0
      chchoice="${chchoice:-1}"
      case "$chchoice" in
        1|8192|8k) chunk_arg="8192" ;;
        2|4096|4k) chunk_arg="4096" ;;
        3|2048|2k) chunk_arg="2048" ;;
        0|q)       return 0 ;;
        *) warn "잘못된 선택입니다: $chchoice"; return 0 ;;
      esac

      echo ""
      echo "  짧은 요청 새치기 (FILL_CUT_IN — 인터럽트 방식, 단독 시 오버헤드 0%):"
      echo "    1) ON  — 인터럽트 새치기 (<=${DEFAULT_CUT_IN_TOKENS} 신규토큰 · 교대 ${DEFAULT_CUT_IN_SLICE_MS}ms) [기본]"
      echo "    2) OFF — 새치기 비활성화"
      echo "    0) 취소"
      local cchoice
      read -r -p "  새치기 선택 [1-2, 기본 1(ON)]: " cchoice || return 0
      cchoice="${cchoice:-1}"
      case "$cchoice" in
        1|on|y|Y)  cut_in_arg="on" ;;
        2|off|n|N) cut_in_arg="off" ;;
        0|q)       return 0 ;;
        *) warn "잘못된 선택입니다: $cchoice"; return 0 ;;
      esac

      echo ""
      echo "  기본 Thinking (미지정 요청 기본값 — 요청에서 reasoning_effort 지정 시 자동 추론):"
      echo "    1) OFF — 기본 즉시 응답 (에이전트/일반 채팅 권장)       [기본]"
      echo "    2) ON  — 모든 요청 기본 추론 활성 (soft 컷 + 자동 안전컷)"
      echo "    3) ON  — 기본 추론 + 4096t 예산 (soft 컷)"
      echo "    0) 취소"
      local thchoice
      read -r -p "  Thinking 선택 [1-3, 기본 1(OFF)]: " thchoice || return 0
      thchoice="${thchoice:-1}"
      case "$thchoice" in
        1|off|n|N) th_args=("--no-thinking") ;;
        2|on|y|Y)  th_args=("--thinking" "--thinking-budget=0" "--soft-cut") ;;
        3|4096)    th_args=("--thinking" "--thinking-budget=4096" "--soft-cut") ;;
        0|q)       return 0 ;;
        *) warn "잘못된 선택입니다: $thchoice"; return 0 ;;
      esac

      echo ""
      echo "  HTTP 요청 본문 상한 (이미지/대용량 컨텍스트):"
      echo "    1) 512 MiB — 멀티턴 대용량 이미지 세션 권장 [기본]"
      echo "    2) 128 MiB — 일반 비전 세션"
      echo "    3)  32 MiB — 가벼운 텍스트 위주"
      echo "    0) 취소"
      local bchoice
      read -r -p "  본문 상한 선택 [1-3, 기본 1(512MiB)]: " bchoice || return 0
      bchoice="${bchoice:-1}"
      case "$bchoice" in
        1|512) body_arg="512" ;;
        2|128) body_arg="128" ;;
        3|32)  body_arg="32" ;;
        0|q)   return 0 ;;
        *) warn "잘못된 선택입니다: $bchoice"; return 0 ;;
      esac

      if [ "$prof" != "16k" ]; then
        echo ""
        echo "  비전 윈도우 / 누적 픽셀 상한 (윈도우 스트리밍 + IMAGE_MEMO=${DEFAULT_IMAGE_MEMO} 자동 적용):"
        if [[ "$variant" == fitq2* ]]; then
          echo "    1)  32K 윈도우 / 4G 픽셀 (Pure FITQ 2.0 VRAM 안전 기본) [기본]"
          echo "    2)  64K 윈도우 / 4G 픽셀"
          echo "    3) 128K 윈도우 / 4G 픽셀 (대용량 비전 · VRAM 여유 확인 필요)"
          echo "    0) 취소"
          local pchoice
          read -r -p "  이미지 상한 선택 [1-3, 기본 1(32K/4G)]: " pchoice || return 0
          pchoice="${pchoice:-1}"
          case "$pchoice" in
            1|32k)           img_tok_arg="32k";  px_arg="4g" ;;
            2|64k)           img_tok_arg="64k";  px_arg="4g" ;;
            3|128k|4g|4096m) img_tok_arg="128k"; px_arg="4g" ;;
            96k)             img_tok_arg="96k";  px_arg="4g" ;;
            0|q)             return 0 ;;
            *) warn "잘못된 선택입니다: $pchoice"; return 0 ;;
          esac
        else
          echo "    1) 128K 윈도우 / 4G 픽셀 (최대 1024장 멀티턴 세션) [기본]"
          echo "    2) 128K 윈도우 / 1G 픽셀 (~500장 FHD)"
          echo "    3)  64K 윈도우 / 256M 픽셀 (VRAM 절약 모드)"
          echo "    0) 취소"
          local pchoice
          read -r -p "  이미지 상한 선택 [1-3, 기본 1(128K/4G)]: " pchoice || return 0
          pchoice="${pchoice:-1}"
          case "$pchoice" in
            1|4g|4096m|128k) img_tok_arg="128k"; px_arg="4g" ;;
            2|1g|1024m)      img_tok_arg="128k"; px_arg="1g" ;;
            3|256|256m|64k)  img_tok_arg="64k";  px_arg="256m" ;;
            96k)             img_tok_arg="96k";  px_arg="4g" ;;
            0|q)             return 0 ;;
            *) warn "잘못된 선택입니다: $pchoice"; return 0 ;;
          esac
        fi

        echo ""
        echo "  64K+ 롱컨텍스트 근사 인덱서 (2-stage IU4 — 디코드 0-bit 무변경):"
        echo "    1) Mode 3 — B=2→4K (384K +7% 가속 · HC flip 0 · NIAH 10/10) [기본]"
        echo "    2) Mode 1 — B=1→4K (최고 정밀 · 150K Top-1 100%)"
        echo "    3) OFF    — Exact BF16 (0-bit 완전 정확)"
        echo "    0) 취소"
        local ichoice
        read -r -p "  인덱서 선택 [1-3, 기본 1(Mode 3)]: " ichoice || return 0
        ichoice="${ichoice:-1}"
        case "$ichoice" in
          1|3|fast|on)   idx_arg="3" ;;
          2|1|safe|hq)   idx_arg="1" ;;
          3|0|off|exact) idx_arg="0" ;;
          0|q)           return 0 ;;
          *) warn "잘못된 선택입니다: $ichoice"; return 0 ;;
        esac
      fi
      ;;
    0|q) return 0 ;;
    *) warn "잘못된 선택입니다: $optchoice"; return 0 ;;
  esac

  if check_running; then
    local yn
    read -r -p "  이미 실행 중입니다. 기존 서버를 중지하고 새 설정(${variant}/${prof}/thermal=${tmode}/chunk=${chunk_arg}/idx=${idx_arg}/cut-in=${cut_in_arg}/body=${body_arg}MiB/img=${img_tok_arg}·${px_arg})으로 전환할까요? [y/N]: " yn || return 0
    case "$yn" in
      y|Y|yes|YES) cmd_stop || return 0 ;;
      *) info "전환을 취소했습니다."; return 0 ;;
    esac
  fi

  cmd_start "$prof" "--${variant}" "--thermal=${tmode}" "--prefill-chunk=${chunk_arg}" "--index-approx=${idx_arg}" "--cut-in=${cut_in_arg}" "--body-mib=${body_arg}" "--image-tokens=${img_tok_arg}" "--max-pixels=${px_arg}" "${th_args[@]}" || true
}

menu_start_mistral5() {
  echo ""
  echo "  [시작 2/3] Mistral 5 Flash 422B (FITQ 2.0 3.5bpw · TP=2) 가중치 선택:"
  echo "    1) 원본 FITQ 2.0       (mistral5-flash-fitq2)        [기본]"
  echo "    2) 비검열 +ablit       (mistral5-flash-fitq2-ablit, 3.2MB Rank-1 사이드카)"
  echo "    0) 돌아가기"
  local vchoice variant
  read -r -p "  가중치 선택 [1-2, 기본 1]: " vchoice || return 0
  vchoice="${vchoice:-1}"
  case "$vchoice" in
    1|o|orig|stock)    variant="orig" ;;
    2|a|ablit|unbound) variant="ablit" ;;
    0|q|c)             return 0 ;;
    *) warn "잘못된 선택입니다: $vchoice"; return 0 ;;
  esac

  local mtp_args=("--draft-k=3")
  local ctx_arg="32k" slots_arg="1" tr_arg="--rdma" tmode="off"

  echo ""
  echo "  [시작 3/3] 실행 옵션 (Mistral 5 Flash · ${variant}):"
  echo "    1) 기본 권장값으로 바로 시작 (MTP K=3 · 32K · 1슬롯 · USB4-RDMA · 120W) [기본]"
  echo "    2) 세부 옵션 직접 조정 (MTP · 컨텍스트 · 슬롯 · 전송 · 전력/팬)"
  echo "    0) 돌아가기"
  local optchoice
  read -r -p "  옵션 선택 [1-2, 기본 1(바로 시작)]: " optchoice || return 0
  optchoice="${optchoice:-1}"
  case "$optchoice" in
    1|fast|go|y|Y) ;;
    2|custom|c)
      echo ""
      echo "  내장 MTP 추측 디코딩 선택 (무손실, +3.77 GB VRAM/노드):"
      echo "    1) MTP K=3 (BF16)       — 파레토 최적 (평균 30.7 · 코딩 37 · JSON 42 tok/s)  [기본]"
      echo "    2) MTP K=3 + N-gram     — RAG/장문 원문 추출 특화 (15K 니들 +25%)"
      echo "    3) OFF (순수 AR)        — 최소 VRAM (89.1 GB/노드, ~19~20 tok/s)"
      echo "    0) 취소"
      local mchoice
      read -r -p "  MTP 선택 [1-3, 기본 1(MTP K=3)]: " mchoice || return 0
      mchoice="${mchoice:-1}"
      case "$mchoice" in
        1|on|mtp|3)     mtp_args=("--draft-k=3") ;;
        2|ngram|hybrid) mtp_args=("--draft-k=3" "--spec-ngram") ;;
        3|off|no|0)     mtp_args=("--no-mtp") ;;
        q)              return 0 ;;
        *) warn "잘못된 선택입니다: $mchoice"; return 0 ;;
      esac

      echo ""
      echo "  컨텍스트 길이 선택:"
      echo "    1) 32K  (권장 — VRAM 92.9 GB / 여유 25.8 GB [MTP ON])  [기본]"
      echo "    2) 64K"
      echo "    3) 131K"
      echo "    0) 취소"
      local cchoice
      read -r -p "  컨텍스트 선택 [1-3, 기본 1(32K)]: " cchoice || return 0
      cchoice="${cchoice:-1}"
      case "$cchoice" in
        1|32k)       ctx_arg="32k" ;;
        2|64k)       ctx_arg="64k" ;;
        3|131k|128k) ctx_arg="131k" ;;
        0|q)         return 0 ;;
        *) warn "잘못된 선택입니다: $cchoice"; return 0 ;;
      esac

      echo ""
      echo "  동시 슬롯 수 선택:"
      echo "    1) 1슬롯 (단독 · 최대 PrefixCache 여유)  [기본]"
      echo "    2) 2슬롯"
      echo "    3) 4슬롯"
      echo "    0) 취소"
      local schoice
      read -r -p "  슬롯 선택 [1-3, 기본 1]: " schoice || return 0
      schoice="${schoice:-1}"
      case "$schoice" in
        1)   slots_arg="1" ;;
        2)   slots_arg="2" ;;
        3|4) slots_arg="4" ;;
        0|q) return 0 ;;
        *) warn "잘못된 선택입니다: $schoice"; return 0 ;;
      esac

      echo ""
      echo "  전송 백엔드 선택:"
      echo "    1) Dual-Rail USB4-RDMA 80G (자동 페어링 · 최고 속도)  [기본]"
      echo "    2) 10GbE TCP (RCCL 폴백)"
      echo "    0) 취소"
      local trchoice
      read -r -p "  전송 선택 [1-2, 기본 1(RDMA)]: " trchoice || return 0
      trchoice="${trchoice:-1}"
      case "$trchoice" in
        1|rdma) tr_arg="--rdma" ;;
        2|tcp)  tr_arg="--tcp" ;;
        0|q)    return 0 ;;
        *) warn "잘못된 선택입니다: $trchoice"; return 0 ;;
      esac

      echo ""
      echo "  전력/팬 동적 제어 선택 (Beelink GTR9 Pro 전용):"
      echo "    1) OFF — 기본 정숙 (120W + BIOS 자동 팬)                     [기본]"
      echo "    2) ON  — 140W 프리필 부스트"
      echo "    3) ON  — 여름 냉각 120W"
      echo "    4) ON  — 여름 + 140W 부스트"
      echo "    0) 취소"
      local tchoice
      read -r -p "  전력/팬 선택 [1-4, 기본 1(OFF)]: " tchoice || return 0
      tchoice="${tchoice:-1}"
      case "$tchoice" in
        1|off|quiet)         tmode="off" ;;
        2|on|boost)          tmode="boost-140w" ;;
        3|summer)            tmode="summer-120w" ;;
        4|summer-boost|max)  tmode="summer-140w" ;;
        0|q)                 return 0 ;;
        *) warn "잘못된 선택입니다: $tchoice"; return 0 ;;
      esac

      if [ "$tmode" != "off" ]; then
        if [ ! -x "$THERMAL_CTL_SCRIPT" ] || ! "$THERMAL_CTL_SCRIPT" preflight; then
          err "전력/팬 동적 제어(${tmode})를 활성화할 수 없습니다 (Beelink GTR9 Pro 전용 · 데몬 설치 필요)."
          return 0
        fi
      fi
      ;;
    0|q) return 0 ;;
    *) warn "잘못된 선택입니다: $optchoice"; return 0 ;;
  esac

  if check_running; then
    local yn
    read -r -p "  이미 LLM 서버가 실행 중입니다. 중지하고 Mistral 5 Flash (${variant}/${ctx_arg}/slots=${slots_arg}/${tr_arg#--}/thermal=${tmode})로 전환할까요? [y/N]: " yn || return 0
    case "$yn" in
      y|Y|yes|YES) cmd_stop || return 0 ;;
      *) info "전환을 취소했습니다."; return 0 ;;
    esac
  fi

  cmd_start_mistral5 "--${variant}" "${mtp_args[@]}" "--ctx=${ctx_arg}" "--slots=${slots_arg}" "${tr_arg}" "--thermal=${tmode}" || true
}

menu_start() {
  echo ""
  echo "  [시작 1/3] 모델 선택:"
  echo "    1) DeepSeek-V4.1-Flash 1214 (StrixFold · FITQ 1.0 / 1.5 Pro · Vision · 524K~1M) [기본]"
  echo "    2) Mistral 5 Flash 422B     (WarpGrid  · FITQ 2.0 3.5bpw · TP=2 RDMA · MTP)"
  echo "    0) 돌아가기"
  local mchoice
  read -r -p "  모델 선택 [1-2, 기본 1(DeepSeek)]: " mchoice || return 0
  mchoice="${mchoice:-1}"
  case "$mchoice" in
    1|ds|deepseek|dsv41) menu_start_deepseek ;;
    2|m5|mistral5)       menu_start_mistral5 ;;
    0|q|c)               return 0 ;;
    *) warn "잘못된 선택입니다: $mchoice"; return 0 ;;
  esac
}

interactive_menu() {
  while true; do
    echo ""
    echo "============================================================"
    echo "  StrixFold 2노드 LLM 제어판"
    menu_status_summary
    echo "============================================================"
    echo "  1) 시작 (모델 · 가중치 · 프로필 · 옵션 선택)           (start)"
    echo "  2) 안전 종료 (LLM 서버만 중지)                         (stop)"
    echo "  3) 서버 상태 상세 확인 (USB4 · 메모리 · GPU · HTTPS)   (status)"
    echo "  4) HTTPS + API Key 테스트                              (test)"
    echo "  5) 접속 정보 & pi agent 설정 보기                      (info)"
    echo "  6) pi agent용 models.json 출력 (192 IP 복사용)         (models-json)"
    echo "  7) 실시간 모니터링 웹 대시보드 (:8899)                 (dashboard)"
    echo "  8) 전력/팬 동적 제어 (GTR9 Pro 전용: off/140W/여름)    (thermal)"
    echo "  9) node0 IP / Standalone 전환 (유선 10.42.0.1 ↔ LAN)   (ip)"
    echo " 10) 양쪽 노드 동시 종료 / 재부팅 (장비 전원)            (poweroff/reboot)"
    echo "  0) 나가기"
    echo "============================================================"
    read -r -p "번호를 선택하세요 [0-10]: " choice || exit 0
    case "${choice:-}" in
      1) menu_start ;;
      2) cmd_stop || true ;;
      3) cmd_status || true ;;
      4) cmd_test || true ;;
      5) cmd_info || true ;;
      6) echo ""; cmd_models_json || true ;;
      7) "$DASHBOARD_CTL_SCRIPT" status || true
         read -r -p "  동작 선택 [start/stop/restart/Enter=돌아가기]: " dact || true
         [ -n "${dact:-}" ] && "$DASHBOARD_CTL_SCRIPT" "$dact" || true ;;
      8) "$THERMAL_CTL_SCRIPT" || true ;;
      9) "$SET_NODE0_IP_SCRIPT" || true; refresh_node0_urls ;;
      10) "$CLUSTER_POWER_SCRIPT" || true ;;
      0) exit 0 ;;
      *) warn "0~10 중에서 선택해 주세요." ;;
    esac
  done
}

case "${1:-menu}" in
  menu|"") interactive_menu ;;
  start)   shift; cmd_start "$@" ;;
  stop)    cmd_stop ;;
  status)  cmd_status ;;
  test)    cmd_test ;;
  info)    cmd_info ;;
  models-json|models) shift; cmd_models_json "$@" ;;
  ip)      shift; exec "$SET_NODE0_IP_SCRIPT" "$@" ;;
  thermal) shift; exec "$THERMAL_CTL_SCRIPT" "$@" ;;
  dashboard|dash|mon|monitor) shift; exec "$DASHBOARD_CTL_SCRIPT" "$@" ;;
  poweroff|off|shutdown) shift; exec "$CLUSTER_POWER_SCRIPT" off "$@" ;;
  reboot)  shift; exec "$CLUSTER_POWER_SCRIPT" reboot "$@" ;;
  *)
    echo "사용법: $0 [start [deepseek] [524k|1m|wide|16k] [--stock|--unbound|--fitq15|--fitq15-unbound] [--prefill-chunk=8192|4096|2048] [...] | start mistral5 [--orig|--ablit] [--mtp|--no-mtp|--draft-k=0..5] [--spec-ngram] [--draft-nvfp4] [--ctx=32k|64k|131k] [--slots=1|2|4] [--chunk=512|1024] [--rdma|--tcp] [--temp=X] [--thinking-budget=N] [--reserve-answer=N] [--thermal=off|boost-140w|summer-120w|summer-140w] | stop | status | test | info | models-json [--deepseek|--mistral5] [--https] [--text-only] [--ip=192.x.x.x] | ip | thermal [off|boost-140w|summer-120w|summer-140w|status] | dashboard [start|stop|restart|status] | poweroff | reboot]"
    exit 2
    ;;
esac
