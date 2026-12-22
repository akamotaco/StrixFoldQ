#!/bin/bash
# test_serve_round_sha.sh: serve_lib.sh's ROUND_LOGITS_SHA key (TF_DS_ROUND_LOGITS_SHA to rank 0 only; nothing when unset
# or empty; never on rank 1's argv). Host only: serve.conf with its paths pointed at a scratch deploy, resolved by
# serve_load + serve_env (+ serve_lanes_cmd on rank 1). Exit 0 when every case passes.
set -u
# shellcheck source=test_serve_common.sh
source "$(cd "$(dirname "$0")" && pwd)/test_serve_common.sh"

check "off by default (rank 0)" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_ROUND_LOGITS_SHA.*" 0
check "empty exports nothing" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_ROUND_LOGITS_SHA.*" 0 ROUND_LOGITS_SHA=
check "ROUND_LOGITS_SHA=1 reaches rank 0" 0 "ENV TF_DS_ROUND_LOGITS_SHA=1" "" 0 ROUND_LOGITS_SHA=1
check "ROUND_LOGITS_SHA=1 beside TRACE_ROUNDS=1 (rank 0)" 0 "ENV TF_DS_TRACE_ROUNDS=1" "" 0 ROUND_LOGITS_SHA=1 TRACE_ROUNDS=1
check "ROUND_LOGITS_SHA=1 not in rank 1 environment" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_ROUND_LOGITS_SHA.*" 1 ROUND_LOGITS_SHA=1
check "ROUND_LOGITS_SHA=1 not on rank 1 argv" 0 "CMD --side" "CMD .*(round-logits|round_logits|ROUND_LOGITS).*" 1 ROUND_LOGITS_SHA=1
serve_test_finish
