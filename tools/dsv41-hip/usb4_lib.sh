#!/usr/bin/env bash
# usb4_lib.sh — Shared USB4 link speed & RDMA lane-0 device pairing helpers.
# Sourced by llm.sh, usb4_cable_test.sh, and ../usb4-rdma/usb4_rdma_ctl.sh.

USB4_SPEED_SCAN_CMD='cnt=0; ok40=0; out=""
for d in /sys/bus/thunderbolt/devices/*-*; do
  [ -f "$d/rx_speed" ] || continue
  cnt=$((cnt + 1))
  rx=$(cat "$d/rx_speed" 2>/dev/null || echo "?")
  rxl=$(cat "$d/rx_lanes" 2>/dev/null || echo "?")
  tx=$(cat "$d/tx_speed" 2>/dev/null || echo "?")
  txl=$(cat "$d/tx_lanes" 2>/dev/null || echo "?")
  if [ "$rx" = "20.0 Gb/s" ] && [ "$rxl" = "2" ] && [ "$tx" = "20.0 Gb/s" ] && [ "$txl" = "2" ]; then
    ok40=$((ok40 + 1))
    out="${out}$(basename "$d")(40G) "
  else
    out="${out}$(basename "$d")(WARN:${rx}x${rxl}/${tx}x${txl}) "
  fi
done
printf "%d|%d|%s\n" "$cnt" "$ok40" "${out% }"'

usb4_scan_local_speeds() {
  local cnt=0 ok40=0 out="" d rx rxl tx txl
  for d in /sys/bus/thunderbolt/devices/*-*; do
    [ -f "$d/rx_speed" ] || continue
    cnt=$((cnt + 1))
    rx=$(cat "$d/rx_speed" 2>/dev/null || echo "?")
    rxl=$(cat "$d/rx_lanes" 2>/dev/null || echo "?")
    tx=$(cat "$d/tx_speed" 2>/dev/null || echo "?")
    txl=$(cat "$d/tx_lanes" 2>/dev/null || echo "?")
    if [ "$rx" = "20.0 Gb/s" ] && [ "$rxl" = "2" ] && [ "$tx" = "20.0 Gb/s" ] && [ "$txl" = "2" ]; then
      ok40=$((ok40 + 1))
      out="${out}$(basename "$d")(40G) "
    else
      out="${out}$(basename "$d")(WARN:${rx}x${rxl}/${tx}x${txl}) "
    fi
  done
  printf "%d|%d|%s\n" "$cnt" "$ok40" "${out% }"
}

usb4_match_rdma_pair() {
  local peer_desc="$1"
  local local_desc="$2"
  python3 - "$peer_desc" "$local_desc" <<'PY'
import sys, re
def parse(txt):
    out = []
    for line in txt.splitlines():
        m = re.match(r'(\S+)\s+tbv\s+l=(\S+)\s+r=(\S+)\s+lane=(\d+)', line.strip())
        if m:
            out.append((m.group(1), m.group(2), m.group(3), int(m.group(4))))
    return out
peer, loc = parse(sys.argv[1]), parse(sys.argv[2])
for pd, pl, pr, plane in peer:
    if plane != 0:
        continue
    for ld, ll, lr, llane in loc:
        if llane == 0 and pl == lr and pr == ll:
            print(f"{pd} {ld}")
            sys.exit(0)
if peer and loc:
    print(f"{peer[0][0]} {loc[0][0]}")
PY
}

usb4_find_rdma_pair() {
  local peer_host="$1"
  local peer_desc local_desc
  peer_desc=$(ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$peer_host" \
    'for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done' 2>/dev/null || true)
  local_desc=$(for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done 2>/dev/null || true)
  usb4_match_rdma_pair "$peer_desc" "$local_desc"
}

usb4_match_rdma_dual_pairs() {
  local peer_desc="$1"
  local local_desc="$2"
  python3 - "$peer_desc" "$local_desc" <<'PY'
import sys, re
def parse(txt):
    out = []
    for line in txt.splitlines():
        m = re.match(r'(\S+)\s+tbv\s+l=(\S+)\s+r=(\S+)\s+lane=(\d+)', line.strip())
        if m:
            out.append((m.group(1), m.group(2), m.group(3), int(m.group(4))))
    return out
peer, loc = parse(sys.argv[1]), parse(sys.argv[2])
p_devs, l_devs = [], []
used_l = set()
for pd, pl, pr, plane in sorted(peer, key=lambda x: x[0]):
    if plane != 0:
        continue
    for ld, ll, lr, llane in loc:
        if llane == 0 and ld not in used_l and pl == lr and pr == ll:
            p_devs.append(pd)
            l_devs.append(ld)
            used_l.add(ld)
            break
if p_devs:
    print(f"{','.join(p_devs[:2])} {','.join(l_devs[:2])}")
elif peer and loc:
    print(f"{peer[0][0]} {loc[0][0]}")
PY
}

usb4_find_rdma_dual_pairs() {
  local peer_host="$1"
  local peer_desc local_desc
  peer_desc=$(ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$peer_host" \
    'for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done' 2>/dev/null || true)
  local_desc=$(for d in /sys/class/infiniband/usb4_rdma*; do [ -e "$d" ] && echo "$(basename "$d") $(cat "$d/node_desc")"; done 2>/dev/null || true)
  usb4_match_rdma_dual_pairs "$peer_desc" "$local_desc"
}
