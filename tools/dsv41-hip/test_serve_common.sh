#!/bin/bash
# test_serve_common.sh: shared scratch deploy + resolve() + check() harness for test_serve_*.sh.
# Sourced by test_serve_images.sh, test_serve_round_sha.sh, test_serve_thinking_budget.sh, test_serve_hc_inline.sh.

here=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit"
echo '{"commit": "0ac8c68c5afc"}' >"$tmp/deploy/DEPLOY.json"
for _f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$_f.f32"
done
pass=0 fail=0

# Override SERVE_TEST_RANK1_CMD=serve_cmd before calling check() if rank 1 should resolve serve_cmd instead of serve_lanes_cmd.
: "${SERVE_TEST_RANK1_CMD:=serve_lanes_cmd}"

# resolve RANK [KEY=VALUE...]: appends overrides to serve.conf, runs serve_load + serve_env + cmd, prints ENV and CMD lines.
resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    if [ "$rank" = 1 ]; then "$SERVE_TEST_RANK1_CMD"; else serve_cmd; fi
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    printf 'CMD %s\n' "${SERVE_CMD[@]}"
    exit 0
  ) 2>&1
}

# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK [KEY=VALUE...]
check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st ok=1
  out=$(resolve "$rank" "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then ok=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then ok=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then ok=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then ok=0; fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

serve_test_finish() {
  echo "$pass passed, $fail failed"
  [ "$fail" = 0 ]
}
