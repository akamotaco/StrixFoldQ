#!/bin/bash
# test_serve_hc_inline.sh: serve_lib.sh's HC_INLINE key (0 or 1; refused with HC_SIDE=1; TF_DS_HC_INLINE=1 to both ranks
# when on, nothing when off). Host only: serve.conf with its paths pointed at a scratch deploy (DEPLOY.json and sparse
# RoPE tables), resolved by serve_load + serve_env (+ serve_cmd's rank 1 argv) in a subshell per case.
# Run: tools/dsv41-hip/test_serve_hc_inline.sh (exit 0 when every case passes).
set -u
# shellcheck source=test_serve_common.sh
source "$(cd "$(dirname "$0")" && pwd)/test_serve_common.sh"

check "off by default: no TF_DS_HC_INLINE (rank 0)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_HC_INLINE.*' 0
check "off by default: no TF_DS_HC_INLINE (rank 1)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_HC_INLINE.*' 1
check "a conf written before the key: off" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_HC_INLINE.*' 0 'unset HC_INLINE'
check "HC_INLINE=0 exports nothing" 0 'ENV TF_DS_REPLAY_FLOOR=0' 'ENV TF_DS_HC_INLINE.*' 0 HC_INLINE=0
check "HC_INLINE=1 reaches rank 0" 0 'ENV TF_DS_HC_INLINE=1' '' 0 HC_INLINE=1
check "HC_INLINE=1 reaches rank 1 (environment)" 0 'ENV TF_DS_HC_INLINE=1' '' 1 HC_INLINE=1
check "HC_INLINE=1 adds no rank 1 argument" 0 'CMD --side' 'CMD (--hc-inline|--inline).*' 1 HC_INLINE=1
check "HC_INLINE=2 refused" 1 '.*HC_INLINE must be 0 or 1, not 2' 'ENV .*' 0 HC_INLINE=2
check "HC_INLINE=yes refused" 1 '.*HC_INLINE must be 0 or 1, not yes' 'ENV .*' 0 HC_INLINE=yes
check "HC_INLINE=1 with HC_SIDE=1 refused (rank 0)" 1 '.*HC_INLINE=1 leaves the mixes no side work: HC_SIDE must be 0' 'ENV .*' 0 HC_INLINE=1 HC_SIDE=1
check "HC_INLINE=1 with HC_SIDE=1 refused (rank 1)" 1 '.*HC_SIDE must be 0' 'ENV .*' 1 HC_INLINE=1 HC_SIDE=1
check "HC_SIDE=1 alone still allowed" 0 'ENV TF_DS_HC_SIDE=1' 'ENV TF_DS_HC_INLINE.*' 0 HC_SIDE=1

serve_test_finish
