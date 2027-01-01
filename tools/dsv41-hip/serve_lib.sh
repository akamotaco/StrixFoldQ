# serve_lib.sh: sourced by serve-rank0.sh, serve-rank1.sh and first_light.sh. Resolves serve.conf (or $TF_SERVE_CONF)
# for one rank on this box into SERVE_CMD (the argv) and SERVE_ENV (the whole environment the rank starts with:
# nothing else leaks in), checks the inputs, and writes the resolved form with identities (resolved.json).
# shellcheck shell=bash

SERVE_TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SERVE_CONF=${TF_SERVE_CONF:-$SERVE_TOOLS/serve.conf}

die() { echo "$(basename "$0"): $*" >&2; exit 1; }

# serve_load RANK: the config for RANK on this box (paths expanded with this box's $HOME and RANK).
serve_load() {
  RANK=$1
  [ -f "$SERVE_CONF" ] || die "no config $SERVE_CONF"
  # shellcheck source=serve.conf
  source "$SERVE_CONF"
  DEPLOY_DIR_RAW=$DEPLOY_DIR  # unexpanded: another box's own $HOME (first_light.sh names rank 0's tools with it)
  local v
  # in this order: a path may name one expanded before it ($BUNDLE)
  for v in DEPLOY_DIR BUNDLE MODEL_DIR RANK_CACHE DS_KIT ENGRAM_DIR TOKEN_MAP RUN_ROOT; do eval "$v=\"${!v}\""; done
  PROMPT_DISK_GIB=${PROMPT_DISK_GIB:-0}
  [ -n "${PROMPT_DISK_DIR:-}" ] && eval "PROMPT_DISK_DIR=\"$PROMPT_DISK_DIR\""
  # the image settings serve.conf describes and TEST_FAULT (TF_DS_TEST_FAULT, recovery tests); empty when not set
  VISION_DIR=${VISION_DIR:-} VISION_BIAS_SHA256=${VISION_BIAS_SHA256:-} TEST_FAULT=${TEST_FAULT:-} MAX_IMAGES=${MAX_IMAGES:-}
  [ -z "$MAX_IMAGES" ] || [[ $MAX_IMAGES =~ ^[1-9][0-9]*$ ]] || die "MAX_IMAGES must be an image count from 1 (empty: the server's 32), not $MAX_IMAGES"
  MAX_IMAGE_TOKENS=${MAX_IMAGE_TOKENS:-}
  [ -z "$MAX_IMAGE_TOKENS" ] ||
    { [[ $MAX_IMAGE_TOKENS =~ ^[1-9][0-9]{3,5}$ ]] && [ "$MAX_IMAGE_TOKENS" -ge 1024 ] && [ "$MAX_IMAGE_TOKENS" -le 131072 ]; } ||
    die "MAX_IMAGE_TOKENS must be an image token count from 1024 to 131072 (empty: the engine's 4096), not $MAX_IMAGE_TOKENS"
  MAX_IMAGE_PIXELS=${MAX_IMAGE_PIXELS:-0}
  [[ $MAX_IMAGE_PIXELS =~ ^[0-9]{1,10}$ ]] || die "MAX_IMAGE_PIXELS must be 0 (default 134217728) or 1048576..4294967296, not $MAX_IMAGE_PIXELS"
  MAX_IMAGE_PIXELS=$((10#$MAX_IMAGE_PIXELS))
  [ "$MAX_IMAGE_PIXELS" = 0 ] || { [ "$MAX_IMAGE_PIXELS" -ge 1048576 ] && [ "$MAX_IMAGE_PIXELS" -le 4294967296 ]; } ||
    die "MAX_IMAGE_PIXELS must be 0 (default 134217728) or 1048576..4294967296, not $MAX_IMAGE_PIXELS"
  [ -n "$VISION_DIR" ] && eval "VISION_DIR=\"$VISION_DIR\""
  WEIGHT_OVERRIDE=${WEIGHT_OVERRIDE:-}
  [ -n "$WEIGHT_OVERRIDE" ] && eval "WEIGHT_OVERRIDE=\"$WEIGHT_OVERRIDE\""
  case $MODALITIES in text|text_image) ;; *) die "MODALITIES must be text or text_image, not $MODALITIES";; esac
  BIN=$DEPLOY_DIR/native-hip/bin
  KIT=$DEPLOY_DIR/$KIT_SUBDIR
  [ "$PARALLEL" -ge 1 ] && [ "$PARALLEL" -le "$STREAMS" ] || die "PARALLEL $PARALLEL must be 1 .. STREAMS ($STREAMS)"
  local f size rows=
  for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
    size=$(stat -L -c %s "$DS_KIT/$f.f32" 2>/dev/null) || die "no RoPE table $DS_KIT/$f.f32 (DS_KIT)"
    [ -z "$rows" ] || [ $((size / 128)) -lt "$rows" ] && rows=$((size / 128))
  done
  # the engine reads a stream's most positions (CONTEXT), a round's 48 rows and one (model.zig rope_rows), 128 B a row
  [ "$CONTEXT" -le $((rows - 49)) ] || die "CONTEXT $CONTEXT is past the RoPE tables' $rows rows (at most $((rows - 49)))"
  # POOL: the streams' shared pool (unset: CONTEXT, one stream may take it all); above CONTEXT, several long streams
  # share it while each request stays within CONTEXT (rank 0 TF_DS_POOL, rank 1 --pool; both ranks --context CONTEXT)
  POOL=${POOL:-$CONTEXT}
  [[ $POOL =~ ^[0-9]+$ ]] && [ "$POOL" -ge "$CONTEXT" ] || die "POOL $POOL must be a position count of at least CONTEXT ($CONTEXT)"
  # the transport: tcp (COLL_KIND host or proxy) or rdma (rdma_proxy.zig; kind rdma, one QP per pair: no stripes)
  TRANSPORT=${TRANSPORT:-tcp} RDMA_DEV0=${RDMA_DEV0:-} RDMA_DEV1=${RDMA_DEV1:-} RDMA_IFNAME=${RDMA_IFNAME:-} RDMA_GID=${RDMA_GID:-3}
  case $TRANSPORT in
    tcp) ;;
    rdma)
      COLL_KIND=rdma
      [ -z "$TP_STRIPE" ] || die "TRANSPORT=rdma: TP_STRIPE must be empty (the rdma collective moves every gather over one QP)"
      [ "${COLL_PROXY_STRIPE_KIB:-0}" = 0 ] || die "TRANSPORT=rdma: COLL_PROXY_STRIPE_KIB must be empty or 0 (no second proxy thread)"
      if [ -n "$RDMA_DEV0$RDMA_DEV1" ]; then
        [ -n "$RDMA_DEV0" ] && [ -n "$RDMA_DEV1" ] || die "TRANSPORT=rdma: RDMA_DEV0 and RDMA_DEV1 come together (both or neither)"
      fi
      [[ $RDMA_GID =~ ^[0-9]+$ ]] && [ "$RDMA_GID" -le 255 ] || die "RDMA_GID must be a GID index 0..255, not $RDMA_GID";;
    *) die "TRANSPORT must be tcp or rdma, not $TRANSPORT";;
  esac
  case $COLL_KIND in host|proxy|rdma) ;; *) die "COLL_KIND must be host or proxy (over tcp), not $COLL_KIND";; esac
  [ "$GRAPHS" = 0 ] || [ "$COLL_KIND" = proxy ] || [ "$COLL_KIND" = rdma ] || die "GRAPHS=1 needs COLL_KIND=proxy or TRANSPORT=rdma (tcp_host is not capturable)"
  local rdma_trailer=0
  [ "$COLL_KIND" = rdma ] && rdma_trailer=64
  [ "$GRAPHS" = 0 ] || [ $((ROUND_ROWS * 64640 * 4 + rdma_trailer)) -le $((COLL_SLOT_KIB * 1024)) ] ||
    die "GRAPHS=1: the head gather at ROUND_ROWS=$ROUND_ROWS ($((ROUND_ROWS * 64640 * 4 + rdma_trailer)) B incl. trailer) exceeds COLL_SLOT_KIB=$COLL_SLOT_KIB"
  [[ ${COLL_DIRECT_KIB:-} =~ ^([0-9]{1,7})?$ ]] || die "COLL_DIRECT_KIB must be empty or a whole number of KiB, not $COLL_DIRECT_KIB"
  # (a configuration written before these settings existed runs with them off)
  SPAWN_UNIT=${SPAWN_UNIT:-0}
  case $SPAWN_UNIT in 0|1) ;; *) die "SPAWN_UNIT must be 0 or 1, not $SPAWN_UNIT";; esac
  REPLAY_FLOOR=${REPLAY_FLOOR:-0} HC_SIDE=${HC_SIDE:-0} HC_INLINE=${HC_INLINE:-0} ENGRAM_AIO=${ENGRAM_AIO:-0} TOP_K_MAX=${TOP_K_MAX:-0} SEED_RANDOM=${SEED_RANDOM:-0}
  ENGRAM_ROW_CACHE_MIB=${ENGRAM_ROW_CACHE_MIB:-0} ENGRAM_ROW_CACHE_MIB_R0=${ENGRAM_ROW_CACHE_MIB_R0:-} ENGRAM_ROW_CACHE_MIB_R1=${ENGRAM_ROW_CACHE_MIB_R1:-} ENGRAM_L1_CACHE_PCT=${ENGRAM_L1_CACHE_PCT:-} ENGRAM_MLOCK=${ENGRAM_MLOCK:-1} ENGRAM_PIN_SCALES=${ENGRAM_PIN_SCALES:-0} ENGRAM_APST_KEEP=${ENGRAM_APST_KEEP:-1}
  L2_PREFETCH=${L2_PREFETCH:-0} LOOP_GUARD=${LOOP_GUARD:-1} DRAFT_TEMPERATURE=${DRAFT_TEMPERATURE:-0}
  FREQUENCY_PENALTY=${FREQUENCY_PENALTY:-0} PRESENCE_PENALTY=${PRESENCE_PENALTY:-0} REPETITION_PENALTY=${REPETITION_PENALTY:-1.0} PENALTY_WINDOW=${PENALTY_WINDOW:-128}
  [[ $FREQUENCY_PENALTY =~ ^-?[0-9]+(\.[0-9]+)?$ ]] && awk -v p="$FREQUENCY_PENALTY" 'BEGIN { exit !(p >= -2 && p <= 2) }' \
    || die "FREQUENCY_PENALTY must be a number in [-2, 2] (0: off), not $FREQUENCY_PENALTY"
  [[ $PRESENCE_PENALTY =~ ^-?[0-9]+(\.[0-9]+)?$ ]] && awk -v p="$PRESENCE_PENALTY" 'BEGIN { exit !(p >= -2 && p <= 2) }' \
    || die "PRESENCE_PENALTY must be a number in [-2, 2] (0: off), not $PRESENCE_PENALTY"
  [[ $REPETITION_PENALTY =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v p="$REPETITION_PENALTY" 'BEGIN { exit !(p > 0 && p <= 10) }' \
    || die "REPETITION_PENALTY must be a number in (0, 10] (1.0: off), not $REPETITION_PENALTY"
  [[ $PENALTY_WINDOW =~ ^[0-9]{1,4}$ ]] && [ "$((10#$PENALTY_WINDOW))" -le 4096 ] \
    || die "PENALTY_WINDOW must be an integer 0..4096 (0 or 128: default 128), not $PENALTY_WINDOW"
  PENALTY_WINDOW=$((10#$PENALTY_WINDOW))
  THINKING_BUDGET=${THINKING_BUDGET:-0} THINKING_BUDGET_MODE=${THINKING_BUDGET_MODE:-hard} THINKING_BUDGET_AUTO=${THINKING_BUDGET_AUTO:-1}
  [[ $THINKING_BUDGET =~ ^[0-9]{1,7}$ ]] || die "THINKING_BUDGET must be a whole number of tokens (0 or empty: unlimited), not $THINKING_BUDGET"
  THINKING_BUDGET=$((10#$THINKING_BUDGET))
  case $THINKING_BUDGET_MODE in hard|soft) ;; *) die "THINKING_BUDGET_MODE must be hard or soft, not $THINKING_BUDGET_MODE";; esac
  case $THINKING_BUDGET_AUTO in 0|1) ;; *) die "THINKING_BUDGET_AUTO must be 0 or 1, not $THINKING_BUDGET_AUTO";; esac
  [[ $DRAFT_TEMPERATURE =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v t="$DRAFT_TEMPERATURE" 'BEGIN { exit !(t <= 100) }' \
    || die "DRAFT_TEMPERATURE must be a number from 0 (off) to 100, not $DRAFT_TEMPERATURE"
  DRAFT_BYPASS_AT=${DRAFT_BYPASS_AT:-0}
  [[ $DRAFT_BYPASS_AT =~ ^(0|[2-8])$ ]] || die "DRAFT_BYPASS_AT must be 0 or 2..8"
  FILL_SLICE_MS=${FILL_SLICE_MS:-0}
  [[ $FILL_SLICE_MS =~ ^[0-9]{1,6}$ ]] || die "FILL_SLICE_MS must be a whole number of ms up to 999999 (0: whole prompt passes)"
  [[ ${QUEUE_MAX:-} =~ ^([0-9]{1,6}|off)?$ ]] || die "QUEUE_MAX must be empty, a whole number of requests up to 999999, or off"
  [[ ${QUEUE_MIB:-} =~ ^([0-9]{1,7}|off)?$ ]] || die "QUEUE_MIB must be empty, a whole number of MiB up to 9999999, or off"
  [[ ${QUEUE_RETRY_S:-} =~ ^[0-9]{0,4}$ ]] || die "QUEUE_RETRY_S must be empty or a whole number of seconds up to 9999"
  FILL_CUT_IN=${FILL_CUT_IN:-0}
  [[ $FILL_CUT_IN =~ ^[0-9]{1,7}$ ]] || die "FILL_CUT_IN must be a whole number of prompt tokens up to 9999999 (0: no cut-ins)"
  FILL_CUT_IN=$((10#$FILL_CUT_IN)) FILL_SLICE_MS=$((10#$FILL_SLICE_MS))
  [ "$FILL_CUT_IN" = 0 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_CUT_IN needs FILL_SLICE_MS above 0: a request cuts in between a prompt's slices"
  # the image keys (rank 0; unset, empty or 0: off, the engine and server as before; none enters the plan text)
  IMAGE_ROWS_CACHE_MIB=${IMAGE_ROWS_CACHE_MIB:-0} IMAGE_MEMO=${IMAGE_MEMO:-0} FILL_IMAGES=${FILL_IMAGES:-0} TOWER_SLICE_MS=${TOWER_SLICE_MS:-0}
  IMAGE_ROWS_BUDGET_MIB=${IMAGE_ROWS_BUDGET_MIB:-0}
  [[ $IMAGE_ROWS_CACHE_MIB =~ ^[0-9]{1,6}$ ]] || die "IMAGE_ROWS_CACHE_MIB must be a whole number of MiB up to 999999 (empty or 0: no rows cache), not $IMAGE_ROWS_CACHE_MIB"
  [[ $IMAGE_ROWS_BUDGET_MIB =~ ^[0-9]{1,6}$ ]] || die "IMAGE_ROWS_BUDGET_MIB must be a whole number of MiB up to 999999 (empty or 0: no budget), not $IMAGE_ROWS_BUDGET_MIB"
  [[ $IMAGE_MEMO =~ ^[0-9]{1,7}$ ]] || die "IMAGE_MEMO must be a whole number of pictures up to 9999999 (empty or 0: no memo), not $IMAGE_MEMO"
  [[ $TOWER_SLICE_MS =~ ^[0-9]{1,6}$ ]] || die "TOWER_SLICE_MS must be a whole number of ms up to 999999 (empty or 0: the tower runs free), not $TOWER_SLICE_MS"
  case $FILL_IMAGES in 0|1) ;; *) die "FILL_IMAGES must be 0 or 1 (empty: 0), not $FILL_IMAGES";; esac
  IMAGE_ROWS_CACHE_MIB=$((10#$IMAGE_ROWS_CACHE_MIB)) IMAGE_ROWS_BUDGET_MIB=$((10#$IMAGE_ROWS_BUDGET_MIB)) IMAGE_MEMO=$((10#$IMAGE_MEMO)) TOWER_SLICE_MS=$((10#$TOWER_SLICE_MS))
  [ "$FILL_IMAGES" = 0 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_IMAGES=1 needs FILL_SLICE_MS above 0: an image prompt reads in those slices"
  # the switch acts only on drafted TP2 shared rounds that can hold that many streams; elsewhere it is off
  if [ "$DRAFTS" != 1 ] || [ "$WORLD" != 2 ] || [ "$DRAFT_BYPASS_AT" -gt "$STREAMS" ]; then DRAFT_BYPASS_AT=0; fi
  for v in REPLAY_FLOOR HC_SIDE HC_INLINE ENGRAM_AIO ENGRAM_PIN_SCALES ENGRAM_APST_KEEP ENGRAM_MLOCK SEED_RANDOM L2_PREFETCH LOOP_GUARD; do case ${!v} in 0|1) ;; *) die "$v must be 0 or 1, not ${!v}";; esac; done
  ENGRAM_SHARD=${ENGRAM_SHARD:-contiguous}
  case $ENGRAM_SHARD in contiguous|interleaved) ;; *) die "ENGRAM_SHARD must be contiguous or interleaved, not $ENGRAM_SHARD";; esac
  [ -z "${HTTP_BODY_LIMIT_MIB:-}" ] ||
    { [[ $HTTP_BODY_LIMIT_MIB =~ ^[1-9][0-9]{0,3}$ ]] && [ "$((10#$HTTP_BODY_LIMIT_MIB))" -ge 1 ] && [ "$((10#$HTTP_BODY_LIMIT_MIB))" -le 1024 ]; } ||
    die "HTTP_BODY_LIMIT_MIB must be 1..1024 MiB (empty: default), not $HTTP_BODY_LIMIT_MIB"
  [[ $ENGRAM_ROW_CACHE_MIB =~ ^[0-9]{1,5}$ ]] || die "ENGRAM_ROW_CACHE_MIB must be a whole number of MiB (0: off), not $ENGRAM_ROW_CACHE_MIB"
  [ -z "$ENGRAM_ROW_CACHE_MIB_R0" ] || [[ $ENGRAM_ROW_CACHE_MIB_R0 =~ ^[0-9]{1,5}$ ]] || die "ENGRAM_ROW_CACHE_MIB_R0 must be a whole number of MiB, not $ENGRAM_ROW_CACHE_MIB_R0"
  [ -z "$ENGRAM_ROW_CACHE_MIB_R1" ] || [[ $ENGRAM_ROW_CACHE_MIB_R1 =~ ^[0-9]{1,5}$ ]] || die "ENGRAM_ROW_CACHE_MIB_R1 must be a whole number of MiB, not $ENGRAM_ROW_CACHE_MIB_R1"
  [ -z "$ENGRAM_L1_CACHE_PCT" ] || { [[ $ENGRAM_L1_CACHE_PCT =~ ^[0-9]{1,3}$ ]] && [ "$((10#$ENGRAM_L1_CACHE_PCT))" -le 100 ]; } || die "ENGRAM_L1_CACHE_PCT must be 0..100 (empty: engine default 80), not $ENGRAM_L1_CACHE_PCT"
  # the inline mixes leave no side work for HC_SIDE's stream (the engine refuses the pair too: Round.useSide)
  [ "$HC_INLINE" = 0 ] || [ "$HC_SIDE" = 0 ] || die "HC_INLINE=1 leaves the mixes no side work: HC_SIDE must be 0"
  [[ $TOP_K_MAX =~ ^[0-9]+$ ]] || die "TOP_K_MAX must be a whole number (0: off), not $TOP_K_MAX"
  # the SSE keepalive (rank 0; unset, empty or 0: off, the server as before)
  [ -z "${SSE_KEEPALIVE:-}" ] || [[ $SSE_KEEPALIVE =~ ^[0-9]+$ ]] ||
    die "SSE_KEEPALIVE must be a whole number of seconds (0 or empty: off), not $SSE_KEEPALIVE"
  # sf-disk (off unless PROMPT_DISK_GIB > 0): it writes what the memory tier keeps, so that must be on
  [[ $PROMPT_DISK_GIB =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "PROMPT_DISK_GIB must be a number of GiB (0: off), not $PROMPT_DISK_GIB"
  if serve_disk_on; then
    awk -v g="${PROMPT_CACHE_GIB:-0}" 'BEGIN { exit !(g > 0) }' || die "PROMPT_DISK_GIB=$PROMPT_DISK_GIB needs PROMPT_CACHE_GIB > 0 (the disk tier writes the kept states)"
    [ "$WORLD" = 2 ] || die "PROMPT_DISK_GIB: the disk tier runs on the TP2 pair (WORLD=2)"
    local k
    for k in PROMPT_DISK_FLOOR_GIB PROMPT_DISK_QUEUE_MIB PROMPT_DISK_MIN_TOKENS PROMPT_DISK_RATE_MIB; do
      [ -z "${!k:-}" ] || [[ ${!k} =~ ^[0-9]+$ ]] || die "$k must be a whole number, not ${!k}"
    done
  fi
}

# serve_disk_on: true when the configuration turns sf-disk on (PROMPT_DISK_GIB > 0).
serve_disk_on() { awk -v g="${PROMPT_DISK_GIB:-0}" 'BEGIN { exit !(g > 0) }'; }

# serve_check: every input this rank reads is here (paths + manifest/vision/bias sha256 checks).
serve_check() {
  local f
  for f in "$MODEL_DIR/config.json" "$MODEL_DIR/tokenizer.json" "$MODEL_DIR/chat_template.jinja" "$RANK_CACHE" "$DS_KIT/engram.json" "$ENGRAM_DIR" "$TOKEN_MAP" "$KIT/manifest.json" \
           "$BIN/tensorfold-native" "$BIN/tf-dsv41-lanes" "$BUNDLE/inputs_manifest.json" "$DEPLOY_DIR/DEPLOY.json"; do
    [ -e "$f" ] || die "rank $RANK: missing $f"
  done
  local sum
  if [ "$MODALITIES" = text_image ]; then
    local bias=$DS_KIT/vision/gate_bias_vl.safetensors
    [ -f "$bias" ] || die "rank $RANK: MODALITIES=text_image needs $bias (tools/dsv41-hip/extract_fitq_vision.py; deploy_rank0.sh --ds-kit copies it)"
    [ -n "$VISION_BIAS_SHA256" ] || die "rank $RANK: MODALITIES=text_image needs VISION_BIAS_SHA256 (the routing biases' sha256)"
    sum=$(sha256sum "$bias" | cut -d' ' -f1)
    [ "$sum" = "$VISION_BIAS_SHA256" ] || die "rank $RANK: $bias is $sum, the config pins $VISION_BIAS_SHA256"
    if [ "$RANK" = 0 ]; then
      [ -n "$VISION_DIR" ] && [ -f "$VISION_DIR/SHA256SUMS" ] || die "rank 0: MODALITIES=text_image needs VISION_DIR, the tower's sidecar with its SHA256SUMS (tools/dsv41-hip/extract_fitq_vision.py); now '$VISION_DIR'"
      (cd "$VISION_DIR" && sha256sum --quiet -c SHA256SUMS) >&2 || die "rank 0: the vision sidecar $VISION_DIR does not match its SHA256SUMS"
    fi
  fi
  if [ -n "$WEIGHT_OVERRIDE" ]; then
    [ -f "$WEIGHT_OVERRIDE" ] || die "rank $RANK: missing weight override $WEIGHT_OVERRIDE"
  fi
  sum=$(sha256sum "$BUNDLE/inputs_manifest.json" | cut -d' ' -f1)
  [ "$sum" = "$BUNDLE_SHA256" ] || die "rank $RANK: inputs_manifest.json is $sum, the config pins $BUNDLE_SHA256"
  # U16: RANK_CACHE holds exactly the cache file the manifest names for this rank (the engine takes any
  # rank<R>of<W>-*.bin, so a stale or substituted cache under another key is refused here), and with VERIFY_REPORT=1
  # an optional per-host report (BUNDLE.verify-rank<R>-<host>.json) must match this manifest.
  python3 - "$BUNDLE/inputs_manifest.json" "$RANK_CACHE" "$RANK" "$WORLD" "${VERIFY_REPORT:-0}" \
    "$BUNDLE.verify-rank$RANK-$(hostname).json" "$BUNDLE_SHA256" <<'PY' || die "rank $RANK: the inputs are not the verified bundle's"
import json, os, sys
manifest, cache, rank, world, need_report, report, sha = sys.argv[1:8]
want = [c["build"]["report"]["file"] for c in json.load(open(manifest))["rank_caches"] if c["rank"] == int(rank)]
have = sorted(n for n in os.listdir(cache) if n.startswith(f"rank{rank}of{world}-") and n.endswith(".bin"))
if len(want) != 1 or have != want:
    sys.exit(f"rank cache {cache} holds {have or 'no cache'}, the manifest names {want}")
if need_report == "1":
    if not os.path.exists(report):
        sys.exit(f"no verify report {report} (set VERIFY_REPORT=0 or generate the per-host verify report)")
    r = json.load(open(report))
    if r.get("status") != "pass" or r.get("rank") != int(rank) or r.get("manifest_sha256") != sha:
        sys.exit(f"verify report {report}: status {r.get('status')}, rank {r.get('rank')}, manifest "
                 f"{r.get('manifest_sha256', 'not recorded')}; wanted pass for rank {rank} and manifest {sha}")
PY
  [ "$TRANSPORT" = rdma ] && serve_rdma_check
  return 0
}

# serve_rdma_check (TRANSPORT=rdma): this rank's device, port, GID, memlock and uverbs (rdma_check.py). The slab the
# proxy registers is 2 x nslot x COLL_SLOT_KIB (plus 2 direct zero-copy buffers + 31/20 engram direct when direct is
# enabled, matching rdma_proxy.zig); memlock must hold at least that plus Engram mlock, and 256 MiB.
serve_rdma_check() {
  local dv=RDMA_DEV$RANK need direct_kib=${COLL_DIRECT_KIB:-} direct_tot=0 nslot=8 engram_mlock_mib=0 args=()
  if [ -z "$direct_kib" ]; then
    if [ "${COLL_SLOT_KIB:-4352}" -ge 20480 ] 2>/dev/null; then
      direct_kib=81920
    else
      direct_kib=0
    fi
  fi
  if [ "$direct_kib" -gt 0 ] 2>/dev/null; then
    nslot=${COLL_SLOTS:-2}
    direct_tot=$(( direct_kib * 2 + (direct_kib * 31) / 20 ))
  else
    nslot=${COLL_SLOTS:-8}
  fi
  if [ "${ENGRAM_MLOCK:-1}" = 1 ]; then
    local rc_var="ENGRAM_ROW_CACHE_MIB_R${RANK}"
    engram_mlock_mib=${!rc_var:-${ENGRAM_ROW_CACHE_MIB:-0}}
    [ "${ENGRAM_PIN_SCALES:-0}" = 1 ] && engram_mlock_mib=$(( engram_mlock_mib + 740 ))
    # EngramHost + prefill_plan + AIO bounce ring (~96 MiB at PREFILL_CHUNK=8192 with 4 KiB AIO slots)
    engram_mlock_mib=$(( engram_mlock_mib + 96 ))
  fi
  need=$(( (2 * nslot * COLL_SLOT_KIB + direct_tot + 1023) / 1024 + engram_mlock_mib ))
  [ "$need" -ge 256 ] || need=256
  [ -n "${!dv:-}" ] && args+=(--dev "${!dv}")
  [ -n "$RDMA_IFNAME" ] && args+=(--ifname "$RDMA_IFNAME")
  [ "$SPAWN_UNIT" = 1 ] && args+=(--memlock-source unit)
  python3 "$SERVE_TOOLS/rdma_check.py" "${args[@]}" --gid "$RDMA_GID" --memlock-mib "$need" >&2 ||
    die "rank $RANK: the rdma check failed on $(hostname) (rdma_check.py above)"
}

# serve_idle (U25): this box is idle before a rank starts: no other engine process, and non-CMA MemAvailable
# (MemAvailable - CmaFree, protecting against Linux 7.0 KHO CMA reservations) at least PEAK_GIB + 8 GiB.
serve_idle() {
  local others avail
  others=$(pgrep -x -d, 'ds4|ds4-server|ds4-bench|tensorfold-nati|tf-dsv41-lanes|tf-dsv41-layer' || true)
  [ -z "$others" ] || die "rank $RANK: $(hostname) is not idle: engine process(es) $others"
  avail=$(awk '/^MemAvailable:/ { a = $2 } /^CmaFree:/ { c = $2 } END { u = a - c; if (u < 0) u = 0; print int(u / 1048576) }' /proc/meminfo)
  [ "$avail" -ge $((PEAK_GIB + 8)) ] || die "rank $RANK: non-CMA MemAvailable ${avail} GiB on $(hostname), a rank needs ${PEAK_GIB} + 8 GiB (check CmaFree / kho=off)"
}

# serve_env: SERVE_ENV, the rank's whole environment (env -i starts it with exactly this).
serve_env() {
  SERVE_ENV=(HOME="$HOME" USER="${USER:-}" PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8
    TF_GPU_STRICT="$GPU_STRICT" TF_HIP_DEVICE="$HIP_DEVICE"
    TF_COLL_STRIPE_MIB="$COLL_STRIPE_MIB" TF_COLL_RTO_MIN_US="$COLL_RTO_MIN_US" TF_COLL_PROGRESS_MS="$COLL_PROGRESS_MS"
    TF_COLL_STAGING="$COLL_STAGING" TF_COLL_KIND="$COLL_KIND" ${AUX:+"TF_DS_AUX=$AUX"} TF_DS_REPLAY_FLOOR="$REPLAY_FLOOR")
  # TF_DS_AUX only when AUX is set: unset is hip (tri_aux.Which.fromEnv), and an empty value is BadSetting at load
  # the proxy settings serve both slot collectives (tcp_proxy and rdma_proxy); the stripe thread is tcp_proxy's only
  case $COLL_KIND in proxy|rdma) SERVE_ENV+=(TF_COLL_PROXY_CPU="$COLL_PROXY_CPU" TF_COLL_SLOT_KIB="$COLL_SLOT_KIB")
    [ -n "${COLL_SLOTS:-}" ] && SERVE_ENV+=(TF_COLL_SLOTS="$COLL_SLOTS") ;; esac
  [ "$COLL_KIND" = rdma ] && [ -n "${COLL_DIRECT_KIB:-}" ] && SERVE_ENV+=(TF_COLL_DIRECT_KIB="$COLL_DIRECT_KIB")
  [ "$COLL_KIND" = proxy ] && SERVE_ENV+=(TF_COLL_PROXY_STRIPE_KIB="${COLL_PROXY_STRIPE_KIB:-0}" TF_COLL_PROXY_CPU2="${COLL_PROXY_CPU2:-7}")
  if [ "$TRANSPORT" = rdma ]; then
    SERVE_ENV+=(TF_RDMA_GID_INDEX="$RDMA_GID")
    [ -n "$RDMA_DEV0" ] && SERVE_ENV+=(TF_RDMA_DEVICES="$RDMA_DEV0,$RDMA_DEV1")   # rank order: rank 0's, rank 1's
    [ -n "$RDMA_IFNAME" ] && SERVE_ENV+=(TF_RDMA_IFNAME="$RDMA_IFNAME")
  fi
  [ -n "${COLL_GPU_WAIT_S:-}" ] && SERVE_ENV+=(TF_COLL_GPU_WAIT_S="$COLL_GPU_WAIT_S")  # (a conf without them: the engine's)
  [ -n "${MEMORY_RESERVE_GIB:-}" ] && SERVE_ENV+=(TENSORFOLD_MEMORY_RESERVE_GIB="$MEMORY_RESERVE_GIB")
  [ -n "${COLL_GPU_WARN_S:-}" ] && SERVE_ENV+=(TF_COLL_GPU_WARN_S="$COLL_GPU_WARN_S")
  # rank 0's Pillow child runs python3 -I, which ignores PYTHONPATH: a Pillow the box lacks comes by TF_PIL_PATH
  [ -n "${PIL_PATH:-}" ] && [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_PIL_PATH="$PIL_PATH")
  # COLL_TIME (1 or sync; empty: off): TF_DS_COLL_TIME, rank 0's collective time by kind on its lanes lines
  [ -n "${COLL_TIME:-}" ] && SERVE_ENV+=(TF_DS_COLL_TIME="$COLL_TIME")
  [ -n "$TP_DATA_PORT" ] && SERVE_ENV+=(TF_TP_DATA_PORT="$TP_DATA_PORT")
  [ -n "$TP_STRIPE" ] && SERVE_ENV+=(TF_TP_STRIPE="$TP_STRIPE")
  [ -n "$ROUND_MS" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_ROUND_MS="$ROUND_MS")
  [ -n "$DRAFT_MS" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_DRAFT_MS="$DRAFT_MS")
  [ -n "${FIX_K:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_FIX_K="$FIX_K")
  [ -n "${FROZEN_TIMING:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_LANES_FROZEN_TIMING="$FROZEN_TIMING")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_DRAFT_BYPASS_AT="$DRAFT_BYPASS_AT")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_FILL_SLICE_MS="$FILL_SLICE_MS")
  [ -n "${QUEUE_MAX:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_MAX="$QUEUE_MAX")
  [ -n "${QUEUE_MIB:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_MIB="$QUEUE_MIB")
  [ -n "${QUEUE_RETRY_S:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_RETRY_S="$QUEUE_RETRY_S")
  [ -n "${HTTP_BODY_LIMIT_MIB:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_HTTP_BODY_LIMIT_MIB="$HTTP_BODY_LIMIT_MIB")
  [ "$RANK" = 0 ] && [ "$FILL_CUT_IN" != 0 ] && SERVE_ENV+=(TF_FILL_CUT_IN="$FILL_CUT_IN")
  # the image keys, rank 0 only and only when on (rank 1's behaviour does not depend on them; --vision-image-memo: serve_cmd)
  [ "$RANK" = 0 ] && [ "$FILL_IMAGES" != 0 ] && SERVE_ENV+=(TF_DS_FILL_IMAGES="$FILL_IMAGES")
  [ "$RANK" = 0 ] && [ "$IMAGE_ROWS_CACHE_MIB" != 0 ] && SERVE_ENV+=(TF_DS_IMAGE_ROWS_CACHE_MIB="$IMAGE_ROWS_CACHE_MIB")
  [ "$RANK" = 0 ] && [ "$IMAGE_ROWS_BUDGET_MIB" != 0 ] && SERVE_ENV+=(TF_DS_IMAGE_ROWS_BUDGET_MIB="$IMAGE_ROWS_BUDGET_MIB")
  [ "$RANK" = 0 ] && [ "$TOWER_SLICE_MS" != 0 ] && SERVE_ENV+=(TF_DS_TOWER_SLICE_MS="$TOWER_SLICE_MS")
  [ -n "${TRACE_ROUNDS:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_TRACE_ROUNDS="$TRACE_ROUNDS")
  [ -n "${ROUND_LOGITS_SHA:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_ROUND_LOGITS_SHA="$ROUND_LOGITS_SHA")
  [ -n "${DECODE_LOGITS_DIR:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_DECODE_LOGITS_DIR="$DECODE_LOGITS_DIR")
  [ -n "${GRAPHS_EAGER:-}" ] && SERVE_ENV+=(TF_DS_GRAPHS_EAGER="$GRAPHS_EAGER")
  [ -n "${GRAPHS_MAX:-}" ] && SERVE_ENV+=(TF_DS_GRAPHS_MAX="$GRAPHS_MAX")
  # the prefetch's forked stream overlaps the graph's main branch only with HIP's segment scheduling (a debug variable)
  [ "$L2_PREFETCH" = 1 ] && SERVE_ENV+=(DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1)
  [ -n "${L2_PREFETCH_MIB:-}" ] && SERVE_ENV+=(TF_DS_L2_PREFETCH_MIB="$L2_PREFETCH_MIB")
  [ -n "${L2_PREFETCH_O_MIB:-}" ] && SERVE_ENV+=(TF_DS_L2_PREFETCH_O_MIB="$L2_PREFETCH_O_MIB")
  [ -n "${L2_PREFETCH_X_MIB:-}" ] && SERVE_ENV+=(TF_DS_L2_PREFETCH_X_MIB="$L2_PREFETCH_X_MIB")
  [ -n "${L2_PREFETCH_HEAD_MIB:-}" ] && SERVE_ENV+=(TF_DS_L2_PREFETCH_HEAD_MIB="$L2_PREFETCH_HEAD_MIB")
  [ -n "${L2_PREFETCH_DRAFT_MIB:-}" ] && SERVE_ENV+=(TF_DS_L2_PREFETCH_DRAFT_MIB="$L2_PREFETCH_DRAFT_MIB")
  # the split doubles Chunk's cap-independent buffers (+474 MB at 16K, +0.62-0.68 GiB per rank at 63,488): serve.conf keeps it on (PREFILL_SPLIT_LARGE=1); LARGE=0 clears it above 16384
  if [ -n "${PREFILL_SPLIT:-}" ] && [ "$PREFILL_SPLIT" != 0 ] && [ "$CONTEXT" -gt 16384 ] && [ "${PREFILL_SPLIT_LARGE:-0}" != 1 ]; then
    echo "serve_lib: PREFILL_SPLIT off at CONTEXT $CONTEXT (> 16384, arena cost unmeasured; PREFILL_SPLIT_LARGE=1 keeps it)" >&2
    PREFILL_SPLIT=
    PREFILL_CHUNK=
  fi
  [ -n "${PREFILL_SPLIT:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_SPLIT="$PREFILL_SPLIT")
  [ -n "${PREFILL_SPLIT_ZIP:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_SPLIT_ZIP="$PREFILL_SPLIT_ZIP")
  [ -n "${PREFILL_CHUNK:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_CHUNK="$PREFILL_CHUNK")
  [ -n "${LOGITS_SHA:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_LOGITS_SHA="$LOGITS_SHA")
  [ -n "${WINDOW_LOGITS:-}" ] && SERVE_ENV+=(TF_DS_WINDOW_LOGITS="$WINDOW_LOGITS")
  # the inline mixes, both ranks alike (the handshake's plan says hc_inline=1); nothing at all when off
  if [ "$HC_INLINE" = 1 ]; then SERVE_ENV+=(TF_DS_HC_INLINE=1); fi
  [ "${DECODE_DIRECT:-1}" = 0 ] && SERVE_ENV+=(TF_DS_DECODE_DIRECT=0)
  [ "${DENSE_BF16_WMMA:-1}" = 0 ] && SERVE_ENV+=(TF_DS_DENSE_BF16_WMMA=0)
  [ "${MOE_PREFILL_BF16:-0}" != 0 ] && SERVE_ENV+=(TF_DS_MOE_PREFILL_BF16="$MOE_PREFILL_BF16")
  [ "${INDEX_APPROX:-0}" != 0 ] && SERVE_ENV+=(TF_DS_INDEX_APPROX="$INDEX_APPROX")
  [ "${DECODE_FP16_GATHER:-0}" != 0 ] && SERVE_ENV+=(TF_DS_DECODE_FP16_GATHER="$DECODE_FP16_GATHER")
  [ "${ATTN_SPLITS_PAR4:-0}" != 0 ] && SERVE_ENV+=(TF_DS_ATTN_SPLITS_PAR4="$ATTN_SPLITS_PAR4")
  [ -n "${EXPERT_TOPP:-}" ] && [ "${EXPERT_TOPP}" != 0 ] && [ "${EXPERT_TOPP}" != off ] && SERVE_ENV+=(TF_DS_EXPERT_TOPP="$EXPERT_TOPP")
  [ "${DRAFT_CAL:-0}" = 1 ] && SERVE_ENV+=(TF_DS_DRAFT_CAL=1)
  [ -n "${DRAFT_TEMP_FLOOR:-}" ] && [ "${DRAFT_TEMP_FLOOR}" != 0 ] && SERVE_ENV+=(TF_DS_DRAFT_TEMP_FLOOR="$DRAFT_TEMP_FLOOR")
  [ -n "${DRAFT_TEMP_SCALE_TOPK:-}" ] && [ "${DRAFT_TEMP_SCALE_TOPK}" != 0 ] && SERVE_ENV+=(TF_DS_DRAFT_TEMP_SCALE_TOPK="$DRAFT_TEMP_SCALE_TOPK")
  # sf-disk, both ranks alike (the handshake compares " disk=1"); nothing at all when off
  if serve_disk_on; then
    mkdir -p "${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}" && chmod 700 "${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}" ||
      die "rank $RANK: cannot make PROMPT_DISK_DIR ${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}"
    SERVE_ENV+=(TF_DS_PROMPT_DISK_GIB="$PROMPT_DISK_GIB" TF_DS_PROMPT_DISK_DIR="${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}")
    [ -n "${PROMPT_DISK_FLOOR_GIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_FLOOR_GIB="$PROMPT_DISK_FLOOR_GIB")
    [ -n "${PROMPT_DISK_QUEUE_MIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_QUEUE_MIB="$PROMPT_DISK_QUEUE_MIB")
    [ -n "${PROMPT_DISK_MIN_TOKENS:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_MIN_TOKENS="$PROMPT_DISK_MIN_TOKENS")
    [ -n "${PROMPT_DISK_RATE_MIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_RATE_MIB="$PROMPT_DISK_RATE_MIB")
  fi
  [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_VISION_DIR="$VISION_DIR")
  # a request's image tokens at most (rank 1: --image-tokens, serve_lanes_cmd); empty: the engine's 4096
  [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && [ -n "$MAX_IMAGE_TOKENS" ] && SERVE_ENV+=(TF_DS_IMAGE_TOKENS="$MAX_IMAGE_TOKENS")
  [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && [ "$MAX_IMAGE_PIXELS" != 0 ] && SERVE_ENV+=(TF_DS_IMAGE_MAX_PIXELS="$MAX_IMAGE_PIXELS")
  [ -n "$TEST_FAULT" ] && SERVE_ENV+=(TF_DS_TEST_FAULT="$TEST_FAULT")
  [ -n "$WEIGHT_OVERRIDE" ] && SERVE_ENV+=(TF_DS_WEIGHT_OVERRIDE="$WEIGHT_OVERRIDE")
  [ "${ENGRAM_ROW_CACHE_MIB:-0}" != 0 ] && SERVE_ENV+=(TF_DS_ENGRAM_ROW_CACHE_MIB="$ENGRAM_ROW_CACHE_MIB")
  [ "$RANK" = 0 ] && [ -n "${ENGRAM_ROW_CACHE_MIB_R0:-}" ] && SERVE_ENV+=(TF_DS_ENGRAM_ROW_CACHE_MIB_R0="$ENGRAM_ROW_CACHE_MIB_R0")
  [ "$RANK" = 1 ] && [ -n "${ENGRAM_ROW_CACHE_MIB_R1:-}" ] && SERVE_ENV+=(TF_DS_ENGRAM_ROW_CACHE_MIB_R1="$ENGRAM_ROW_CACHE_MIB_R1")
  [ -n "${ENGRAM_L1_CACHE_PCT:-}" ] && SERVE_ENV+=(TF_DS_ENGRAM_L1_CACHE_PCT="$ENGRAM_L1_CACHE_PCT")
  [ "${ENGRAM_MLOCK:-1}" != 1 ] && SERVE_ENV+=(TF_DS_ENGRAM_MLOCK="$ENGRAM_MLOCK")
  [ "${ENGRAM_PIN_SCALES:-0}" != 0 ] && SERVE_ENV+=(TF_DS_ENGRAM_PIN_SCALES="$ENGRAM_PIN_SCALES")
  [ "${ENGRAM_APST_KEEP:-1}" != 1 ] && SERVE_ENV+=(TF_DS_ENGRAM_APST_KEEP="$ENGRAM_APST_KEEP")
  [ "${ENGRAM_SHARD:-contiguous}" != contiguous ] && SERVE_ENV+=(TF_DS_ENGRAM_SHARD="$ENGRAM_SHARD")
  # the launch's identity in the peers' handshake (U46): the deployed commit, the bundle's and serve.conf's hashes
  local commit
  commit=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["commit"])' "$DEPLOY_DIR/DEPLOY.json")
  SERVE_ENV+=(TF_DS_DEPLOY="$commit" TF_DS_BUNDLE="$BUNDLE_SHA256" TF_DS_CONF="$(sha256sum "$SERVE_CONF" | cut -d' ' -f1)")
  # rank 1's run dir, where first_light.sh down leaves its stop marker (exit 0 on a stop, 1 on a lost peer)
  [ "$RANK" = 1 ] && [ -n "${RUN:-}" ] && SERVE_ENV+=(TF_TFP_RUN="$RUN")
  if [ "$RANK" = 0 ]; then
    SERVE_ENV+=(TENSORFOLD_HIP_MEMORY_LIMIT_GB="$MEMORY_LIMIT_GB" TF_DS_MODALITIES="$MODALITIES"
      TF_DS_GRAPHS="$GRAPHS" TF_DS_ARENA_GIB="$ARENA_GIB"
      TF_TP_WORLD="$WORLD" TF_TP_MASTER="$MASTER_IP" TF_TP_PORT="$TP_PORT" TF_DS_RANK_CACHE="$RANK_CACHE"
      TF_DS_KIT="$DS_KIT" TF_DS_ENGRAM="$ENGRAM_DIR" TF_DS_TOKEN_MAP="$TOKEN_MAP" TF_DS_STREAMS="$STREAMS"
      TF_DS_ROUND_ROWS="$ROUND_ROWS" TENSORFOLD_HIP_KERNELS="$KIT" TF_DS_HC_SIDE="$HC_SIDE" TF_DS_ENGRAM_AIO="$ENGRAM_AIO"
      TF_TOP_K_MAX="$TOP_K_MAX" TF_SEED_RANDOM="$SEED_RANDOM" TF_DS_L2_PREFETCH="$L2_PREFETCH" TF_DS_POOL="$POOL")
    if [ -n "${SSE_KEEPALIVE:-}" ] && [ "$SSE_KEEPALIVE" != 0 ]; then
      SERVE_ENV+=(TENSORFOLD_SSE_KEEPALIVE="$SSE_KEEPALIVE")
    fi
  fi
}

# serve_lanes_cmd: SERVE_CMD, tf-dsv41-lanes for this rank with the configuration's engine settings (rank 1's serving
# command; with rank 0 and --requests, the lane gate of the same configuration: qual/lane_gate.sh).
serve_lanes_cmd() {
  SERVE_CMD=("$BIN/tf-dsv41-lanes" "$MODEL_DIR" "$RANK_CACHE" "$RANK" "$WORLD" "$MASTER_IP" "$TP_PORT" "$DS_KIT"
    --pool "$POOL" --context "$CONTEXT" --streams "$STREAMS" --round-rows "$ROUND_ROWS" --drafts "$DRAFTS"
    --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" --modalities "$MODALITIES" --hip-kit "$KIT"
    --arena-gib "$ARENA_GIB" --graphs "$GRAPHS" --side "$HC_SIDE" --aio "$ENGRAM_AIO" --prefetch "$L2_PREFETCH")
  [ -n "$ROUND_MS" ] && SERVE_CMD+=(--round-ms "$ROUND_MS")
  [ -n "$DRAFT_MS" ] && SERVE_CMD+=(--draft-ms "$DRAFT_MS")
  if [ "$MODALITIES" = text_image ] && [ -n "$MAX_IMAGE_TOKENS" ]; then SERVE_CMD+=(--image-tokens "$MAX_IMAGE_TOKENS"); fi
  return 0
}

# serve_cmd: SERVE_CMD, the rank's argv. Rank 1's --pool, --context, --streams, --round-rows and --graphs are rank 0's
# TF_DS_POOL, --context, TF_DS_STREAMS, TF_DS_ROUND_ROWS and TF_DS_GRAPHS (upstream #25), from the same variables
# (tf-dsv41-lanes reads --graphs, --side, --aio and --prefetch, not TF_DS_GRAPHS, TF_DS_HC_SIDE, TF_DS_ENGRAM_AIO and
# TF_DS_L2_PREFETCH); rank 1's --image-tokens is rank 0's TF_DS_IMAGE_TOKENS (MAX_IMAGE_TOKENS, text_image only).
serve_cmd() {
  if [ "$RANK" = 0 ]; then
    SERVE_CMD=("$BIN/tensorfold-native" serve "$MODEL_DIR" --host "$SERVE_HOST" --port "$SERVE_PORT" --name "$SERVE_NAME"
      --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS" --temperature "$TEMPERATURE"
      --prompt-cache-gib "$PROMPT_CACHE_GIB" --no-update-check)
    [ "$THINKING" = 1 ] && SERVE_CMD+=(--thinking) || SERVE_CMD+=(--no-thinking)
    # (0 / hard / auto=1: the flags are left out, matching defaults and builds without them)
    [ "$THINKING_BUDGET" = 0 ] || SERVE_CMD+=(--thinking-budget "$THINKING_BUDGET")
    [ "$THINKING_BUDGET_MODE" = hard ] || SERVE_CMD+=(--thinking-budget-mode "$THINKING_BUDGET_MODE")
    [ "$THINKING_BUDGET_AUTO" = 1 ] || SERVE_CMD+=(--no-thinking-budget-auto)
    [ "$LOOP_GUARD" = 1 ] && SERVE_CMD+=(--loop-guard)
    # (0: the flag is left out, the argv of a build without it)
    awk -v t="$DRAFT_TEMPERATURE" 'BEGIN { exit !(t > 0) }' && SERVE_CMD+=(--draft-temperature "$DRAFT_TEMPERATURE")
    # (0 / 1.0 / 128: the flags are left out, matching defaults and builds without them)
    awk -v p="$FREQUENCY_PENALTY" 'BEGIN { exit !(p != 0) }' && SERVE_CMD+=(--frequency-penalty "$FREQUENCY_PENALTY")
    awk -v p="$PRESENCE_PENALTY" 'BEGIN { exit !(p != 0) }' && SERVE_CMD+=(--presence-penalty "$PRESENCE_PENALTY")
    awk -v p="$REPETITION_PENALTY" 'BEGIN { exit !(p != 1) }' && SERVE_CMD+=(--repetition-penalty "$REPETITION_PENALTY")
    if [ "$PENALTY_WINDOW" != 0 ] && [ "$PENALTY_WINDOW" != 128 ]; then SERVE_CMD+=(--penalty-window "$PENALTY_WINDOW"); fi
    [ "$DRAFTS" = 1 ] || SERVE_CMD+=(--no-drafts)
    # (empty: the flag is left out, the server's default)
    [ -z "$MAX_IMAGES" ] || SERVE_CMD+=(--vision-max-images "$MAX_IMAGES")
    # (0: the flag is left out, the argv of a build without it)
    [ "$IMAGE_MEMO" = 0 ] || SERVE_CMD+=(--vision-image-memo "$IMAGE_MEMO")
  else
    serve_lanes_cmd
    [ -n "${LOGITS_SHA:-}" ] && SERVE_CMD+=(--logits-sha "$LOGITS_SHA")
  fi
  return 0
}

# serve_resolved FILE: the resolved configuration and this box's identities (what ran, from which bytes).
serve_resolved() {
  python3 - "$1" "$RANK" "$(hostname)" "$SERVE_CONF" "$DEPLOY_DIR" "$KIT" "$RANK_CACHE" "${SERVE_CMD[@]}" -- "${SERVE_ENV[@]}" <<'PY'
import hashlib, json, os, sys, time
out, rank, host, conf, deploy, kit, cache = sys.argv[1:8]
rest = sys.argv[8:]
cut = rest.index("--")
cmd, env = rest[:cut], rest[cut + 1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
dep = json.load(open(os.path.join(deploy, "DEPLOY.json")))
caches = sorted(n for n in os.listdir(cache) if n.startswith(f"rank{rank}of"))
json.dump({
    "schema": "tf-port-serve/1", "rank": int(rank), "host": host, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "config": conf, "config_sha256": sha(conf), "deploy": {"dir": os.path.realpath(deploy), "commit": dep.get("commit"), "tree": dep.get("tree")},
    "binary_sha256": sha(cmd[0]), "kit_manifest_sha256": sha(os.path.join(kit, "manifest.json")), "rank_cache_files": caches,
    "argv": cmd, "env": dict(e.split("=", 1) for e in env),
}, open(out, "w"), indent=1)
PY
}

# serve_unit NAME DIR: the transient user unit's name for a run's process (SPAWN_UNIT=1): tfp-NAME-<run id>.
serve_unit() { echo "tfp-$1-$(basename "$2" | tr -dc '0-9A-Za-z' | tail -c 24)"; }

# serve_unit_start UNIT LOG CMD...: CMD as the transient user unit UNIT (its output appended to LOG, cwd the log's
# directory), outside the caller's session: logind's KillUserProcesses=yes ends a session's processes with the session,
# a unit under the user manager stays. The unit's main process is CMD; nothing stops it but the caller (serve_stop,
# serve_lock_release), and a finished unit is collected.
serve_unit_start() {
  local unit=$1 log=$2; shift 2
  systemctl --user reset-failed "$unit" >/dev/null 2>&1 || true
  systemd-run --user --quiet --collect --unit "$unit" -p WorkingDirectory="$(dirname "$log")" \
    -p StandardOutput=append:"$log" -p StandardError=append:"$log" -- "$@" ||
    die "systemd-run --user could not start unit $unit on $(hostname) (SPAWN_UNIT=1 needs a user manager)"
}

# serve_spawn PIDFILE LOG LOCKED: start SERVE_CMD with exactly SERVE_ENV in the background (on ENGINE_CPUS when set),
# under this box's GPU lock unless LOCKED is 1 (the caller holds it); PIDFILE gets the rank's own pid (not the lock
# wrapper's: a signal to it reaches the rank), written once the lock is held and the rank starts. SPAWN_UNIT=1: the
# rank runs as the transient user unit tfp-rank<R>-<run id> instead of a nohup'd child of this session.
serve_spawn() {
  local pidfile=$1 log=$2 locked=$3 lock=() pin=() wrap=() wv=WRAP$RANK
  [ "$locked" = 1 ] || lock=(flock -w "$LOCK_WAIT_S" /var/tmp/halo-gpu.lock)
  [ -n "${ENGINE_CPUS:-}" ] && pin=(taskset -c "$ENGINE_CPUS")
  [ -n "${!wv:-}" ] && read -ra wrap <<< "${!wv}"
  rm -f "$pidfile"
  local i
  if [ "$SPAWN_UNIT" = 1 ]; then
    local unit; unit=$(serve_unit "rank$RANK" "$(dirname "$pidfile")")
    : > "$log"
    serve_unit_start "$unit" "$log" "${lock[@]}" "$SERVE_TOOLS/pidexec.sh" "$pidfile" "${pin[@]}" env -i "${SERVE_ENV[@]}" "${wrap[@]}" "${SERVE_CMD[@]}"
    for i in $(seq 1 "$LOCK_WAIT_S"); do
      [ -s "$pidfile" ] && return 0
      systemctl --user is-active --quiet "$unit" || die "the rank did not start (unit $unit ended: lock wait or exec failed; $log)"
      sleep 1
    done
    systemctl --user stop "$unit" >/dev/null 2>&1 || true
    die "the GPU lock on $(hostname) was not free within ${LOCK_WAIT_S}s"
  fi
  # in the run's directory (the log's): the deployment is read-only, and a wrapper (rocprofv3) writes beside it
  (cd "$(dirname "$log")" && exec nohup "${lock[@]}" sh -c 'echo $$ > "$0"; exec "$@"' "$pidfile" "${pin[@]}" env -i "${SERVE_ENV[@]}" "${wrap[@]}" "${SERVE_CMD[@]}") </dev/null >"$log" 2>&1 &
  local wrapper=$!
  for i in $(seq 1 "$LOCK_WAIT_S"); do
    [ -s "$pidfile" ] && return 0
    kill -0 "$wrapper" 2>/dev/null || die "the rank did not start (lock wait or exec failed; $log)"
    sleep 1
  done
  [ -s "$pidfile" ] && return 0
  pkill -P "$wrapper" 2>/dev/null || true
  kill "$wrapper" 2>/dev/null || true
  die "the GPU lock on $(hostname) was not free within ${LOCK_WAIT_S}s"
}

# serve_latest: the latest run's id on this box (RUN_ROOT/latest points at it), or nothing.
serve_latest() { basename "$(readlink "$RUN_ROOT/latest" 2>/dev/null)" 2>/dev/null || true; }

# serve_pid FILE: the live pid in FILE, or nothing.
serve_pid() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null && cat "$1"; return 0; }

# serve_stop PIDFILE NAME: SIGTERM, then SIGKILL after STOP_TIMEOUT_S.
serve_stop() {
  local pid; pid=$(serve_pid "$1")
  [ -n "$pid" ] || { echo "$2: not running"; return 0; }
  kill -TERM "$pid" 2>/dev/null || true
  local i
  for i in $(seq 1 "$STOP_TIMEOUT_S"); do kill -0 "$pid" 2>/dev/null || { echo "$2: stopped ($pid)"; return 0; }; sleep 1; done
  kill -KILL "$pid" 2>/dev/null || true
  echo "$2: killed after ${STOP_TIMEOUT_S}s ($pid)"
}

# serve_lock_hold DIR [WAIT_S]: hold this box's GPU lock for the run (a holder process; its pid in DIR/lock.pid once
# held), waiting at most WAIT_S (default LOCK_WAIT_S); a holder that did not get it in time is taken down, never left.
# The holder (lock_watch.sh) lets the lock go when this box's rank (DIR/rank<R>.pid) ends, also when nothing stopped it.
serve_lock_hold() {
  local dir=$1 wait=${2:-$LOCK_WAIT_S} i
  rm -f "$dir/lock.pid"
  [ -n "$(serve_pid "$dir/rank$RANK.pid")" ] || rm -f "$dir/rank$RANK.pid"  # an earlier rank's, in a reused run dir
  if [ "$SPAWN_UNIT" = 1 ]; then  # the holder as a unit (tfp-lock<R>-<run id>): it must outlive this session too
    local unit; unit=$(serve_unit "lock$RANK" "$dir")
    serve_unit_start "$unit" "$dir/lock.log" flock -w "$wait" /var/tmp/halo-gpu.lock "$SERVE_TOOLS/pidexec.sh" "$dir/lock.pid" \
      "$SERVE_TOOLS/lock_watch.sh" "$dir/rank$RANK.pid"
    for i in $(seq 1 "$wait"); do
      [ -s "$dir/lock.pid" ] && return 0
      systemctl --user is-active --quiet "$unit" || break
      sleep 1
    done
    [ -s "$dir/lock.pid" ] && return 0
    systemctl --user stop "$unit" >/dev/null 2>&1 || true; rm -f "$dir/lock.pid"
    die "the GPU lock on $(hostname) was not free within ${wait}s"
  fi
  nohup flock -w "$wait" /var/tmp/halo-gpu.lock sh -c "echo \$\$ > '$dir/lock.pid'; exec '$SERVE_TOOLS/lock_watch.sh' '$dir/rank$RANK.pid'" \
    </dev/null >/dev/null 2>&1 &
  local holder=$!
  for i in $(seq 1 "$wait"); do
    [ -s "$dir/lock.pid" ] && return 0
    kill -0 "$holder" 2>/dev/null || break
    sleep 1
  done
  [ -s "$dir/lock.pid" ] && return 0
  # flock gave up, or got the lock just now: its child (the sleeping holder) and flock itself go
  pkill -P "$holder" 2>/dev/null; kill "$holder" 2>/dev/null; rm -f "$dir/lock.pid"
  die "the GPU lock on $(hostname) was not free within ${wait}s"
}

serve_lock_release() { local pid; pid=$(serve_pid "$1/lock.pid"); [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; rm -f "$1/lock.pid"; return 0; }
