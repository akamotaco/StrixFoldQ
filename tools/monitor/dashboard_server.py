#!/usr/bin/env python3
"""StrixFold 2-Node Real-Time Monitoring Dashboard Server (stdlib-only, zero pip deps).

Runs on node1 (default 0.0.0.0:8899) and aggregates live telemetry from BOTH nodes
with zero impact on LLM inference:
  - IPs & Network (node0/node1 LAN, 10GbE direct, RDMA tbv0, API proxy, optional external relay)
  - USB4 40G + 40G dual-link verification & per-rail RDMA throughput / rx_lost_frames delta
  - Collectives host=0 fallback check, amd_iommu=off, kho=off, SMU H2H
  - GPU busy %, SCLK MHz, Power W / TDP cap, CPU %, Temp °C, IT8613E Fan RPM/PWM, GTT & Non-CMA RAM
  - Live LLM decode/prefill tok/s, active/waiting streams, per-slot KV cache %, MTP acceptance %,
    P50/P95 TTFT, prompt cache hit rate, recent completed requests
  - Automated anomaly alerts + tabbed live log viewer (rank0, rank1, kernel node1/node0, alerts)

Usage:
  python3 dashboard_server.py [--host 0.0.0.0] [--port 8899] [--node0 node0-lan] [--interval 2.0]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from node_probe import (  # noqa: E402
    collect_ips as collect_local_ips,
    collect_local_rank1,
    collect_rdma as collect_local_rdma,
    collect_sys as collect_local_sys,
    collect_usb4 as collect_local_usb4,
    rtxt as _rtxt,
)
from usage_store import DEFAULT_DB_PATH, DEFAULT_TZ, UsageStore  # noqa: E402
from setup_bundle import (  # noqa: E402
    API_KEY_PLACEHOLDER,
    DEFAULT_BUNDLE_DIR,
    DEFAULT_CA_CRT,
    build_models_json,
    detect_active_serving,
    load_bundle_manifest,
    render_install_ps1,
    render_install_sh,
    resolve_download_path,
)

HTML_PATH = HERE / "dashboard.html"
STATE_DIR = Path.home() / ".config" / "strixfold"
NODE0_IP_FILE = STATE_DIR / "node0_ip"

# Compact remote probe executed on node0 via persistent SSH ControlMaster (~20ms/tick),
# loaded directly from node_probe.py so local node1 and remote node0 share one implementation.
REMOTE_NODE0_PY = (HERE / "node_probe.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Prometheus & Log Parsers
# ---------------------------------------------------------------------------

_METRIC_LINE_RE = re.compile(r'^([a-zA-Z0-9_:]+)(?:\{([^}]*)\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|\+Inf|-Inf)$')


def parse_prometheus_metrics(text: str) -> dict[str, Any]:
    scalars: dict[str, float] = {}
    kv_pools: dict[str, float] = {}
    ttft_buckets: list[tuple[float, float]] = []
    lat_buckets: list[tuple[float, float]] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC_LINE_RE.match(line)
        if not m:
            continue
        name, labels_str, val_str = m.group(1), m.group(2) or "", m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if not labels_str:
            scalars[name] = val
        elif name == "tensorfold:kv_cache_usage_ratio":
            lm = re.search(r'pool="([^"]+)"', labels_str)
            if lm:
                kv_pools[lm.group(1)] = val
        elif name == "tensorfold:time_to_first_token_seconds_bucket":
            lm = re.search(r'le="([^"]+)"', labels_str)
            if lm:
                le = math.inf if lm.group(1) == "+Inf" else float(lm.group(1))
                ttft_buckets.append((le, val))
        elif name == "tensorfold:request_latency_seconds_bucket":
            lm = re.search(r'le="([^"]+)"', labels_str)
            if lm:
                le = math.inf if lm.group(1) == "+Inf" else float(lm.group(1))
                lat_buckets.append((le, val))

    def hist_quantile(buckets: list[tuple[float, float]], q: float) -> float | None:
        if not buckets:
            return None
        sb = sorted(buckets, key=lambda x: x[0])
        total = sb[-1][1]
        if total <= 0:
            return None
        target = q * total
        prev_le = 0.0
        prev_c = 0.0
        for le, cnt in sb:
            if cnt >= target:
                if math.isinf(le):
                    return prev_le
                if cnt == prev_c:
                    return le
                frac = (target - prev_c) / (cnt - prev_c)
                return prev_le + frac * (le - prev_le)
            prev_le = le
            prev_c = cnt
        return prev_le

    gen_tot = scalars.get("tensorfold:generation_tokens_total", 0.0)
    prompt_tot = scalars.get("tensorfold:prompt_tokens_total", 0.0)
    dec_s = scalars.get("tensorfold:request_decode_seconds_sum", 0.0)
    pre_s = scalars.get("tensorfold:request_prefill_time_seconds_sum", 0.0)
    drafted = scalars.get("tensorfold:mtp_drafted_total", 0.0)
    accepted = scalars.get("tensorfold:mtp_accepted_total", 0.0)
    req_cnt = int(scalars.get("tensorfold:request_latency_seconds_count", 0.0))

    return {
        "requests_running": int(scalars.get("tensorfold:requests_running", 0.0)),
        "requests_waiting": int(scalars.get("tensorfold:requests_waiting", 0.0)),
        "generation_tokens_running": int(scalars.get("tensorfold:generation_tokens_running", 0.0)),
        "requests_completed": req_cnt,
        "prompt_tokens_total": int(prompt_tot),
        "generation_tokens_total": int(gen_tot),
        "decode_seconds_sum": round(dec_s, 4),
        "prefill_seconds_sum": round(pre_s, 4),
        "avg_decode_tok_s": round(gen_tot / dec_s, 1) if dec_s > 0 else 0.0,
        "avg_prefill_tok_s": round(prompt_tot / pre_s, 1) if pre_s > 0 else 0.0,
        "mtp_drafted_total": int(drafted),
        "mtp_accepted_total": int(accepted),
        "mtp_accept_pct": round(100.0 * accepted / drafted, 1) if drafted > 0 else 0.0,
        "ttft_p50_s": round(hist_quantile(ttft_buckets, 0.50), 3) if hist_quantile(ttft_buckets, 0.50) is not None else None,
        "ttft_p95_s": round(hist_quantile(ttft_buckets, 0.95), 3) if hist_quantile(ttft_buckets, 0.95) is not None else None,
        "latency_p50_s": round(hist_quantile(lat_buckets, 0.50), 2) if hist_quantile(lat_buckets, 0.50) is not None else None,
        "latency_p95_s": round(hist_quantile(lat_buckets, 0.95), 2) if hist_quantile(lat_buckets, 0.95) is not None else None,
        "client_disconnections": int(scalars.get("tensorfold:client_disconnections_total", 0.0)),
        "preemptions": int(scalars.get("tensorfold:preemptions_total", 0.0)),
        "kv_pools": [{"pool": k, "ratio": round(v, 5), "pct": round(v * 100.0, 2)} for k, v in sorted(kv_pools.items())],
    }


_COLL_RE = re.compile(r"collectives.*?staged\s+(\d+),\s*cable1\s+(\d+),\s*cable2\s+(\d+),\s*host\s+(\d+)")
_PCACHE_RE = re.compile(
    r"prompt cache:.*?(\d+)\s+states,\s*(\d+)\s+MiB\s+and\s+(\d+)\s+MiB\s+spare\s+of\s+(\d+)\s+MiB\s*\(hits\s+(\d+),\s*misses\s+(\d+),\s*evicted\s+(\d+),\s*refused\s+(\d+),\s*failed\s+(\d+)\)"
)
_DONE_RE = re.compile(
    r"\[tensorfold\]\s+done\s+(\S+)\s+prompt=(\d+)\s+cached=(\d+)\s+thinking=(\S+)\s+effort=(\S+)\s+tokens=(\d+)\s+sha=(\S+)\s+finish=(\S+)(?:\s+loop=period:(\d+))?(?:\s+budget=(\S+))?\s+rounds=(\d+)\s+accepted=(\d+)/(\d+)"
)
_SFDISK_RE = re.compile(r"sf-disk:.*event=(\S+).*result=(\S+).*tokens=(\d+).*bytes=(\d+)\s+ms=(\d+)")
_SFDISK_FAIL_RE = re.compile(r"sf-disk:.*result=(?:failed|bad)\b", re.IGNORECASE)
_ERR_RE = re.compile(r"\b(error|err:|fatal|panic|oom|killed|traceback|refused [1-9]|failed [1-9]|result=failed|result=bad|warn:|warning)\b", re.IGNORECASE)
_NOISE_RE = re.compile(
    r"(amdxdna.*SVA bind device failed|workqueue:.*hogged CPU|kauditd_printk_skb:.*callbacks suppressed)",
    re.IGNORECASE,
)
_HARD_ERR_RE = re.compile(
    r"\b(fatal|panic|oom|out of memory|killed process|traceback|segfault|error:|err:|refused [1-9]|failed [1-9]|result=failed|result=bad|link down|disconnected)\b",
    re.IGNORECASE,
)
_WARN_LINE_RE = re.compile(
    r"(native RX lost|descriptor rejected|native retransmit|\bwarn\b|\bwarning\b|throttl)",
    re.IGNORECASE,
)
_INFO_LINE_RE = re.compile(r"(native ACK matched after retry)", re.IGNORECASE)


def classify_log_line(source: str, line: str) -> str:
    """Classify a log line into 'err' | 'warn' | 'info' | 'noise'."""
    if source == "CRIT":
        return "err"
    if source == "WARN":
        return "warn"
    if source == "INFO":
        return "info"
    if _NOISE_RE.search(line):
        return "noise"
    if _INFO_LINE_RE.search(line):
        return "info"
    if _WARN_LINE_RE.search(line):
        return "warn"
    if _SFDISK_FAIL_RE.search(line):
        return "err"
    if _HARD_ERR_RE.search(line) and not line.startswith("info: prompt cache:") and not line.startswith("info: sf-disk:"):
        return "err"
    return "info"


def parse_rank_logs(rank0_lines: list[str], rank1_lines: list[str]) -> dict[str, Any]:
    coll = {"staged": 0, "cable1": 0, "cable2": 0, "host": 0}
    pcache: dict[str, Any] = {}
    recent_done: list[dict[str, Any]] = []
    sfdisk_last: dict[str, Any] = {}
    log_issues: list[dict[str, str]] = []

    for line in rank0_lines:
        mc = _COLL_RE.search(line)
        if mc:
            coll = {"staged": int(mc.group(1)), "cable1": int(mc.group(2)), "cable2": int(mc.group(3)), "host": int(mc.group(4))}
        mp = _PCACHE_RE.search(line)
        if mp:
            hits, misses = int(mp.group(5)), int(mp.group(6))
            pcache = {
                "states": int(mp.group(1)),
                "used_mib": int(mp.group(2)),
                "spare_mib": int(mp.group(3)),
                "total_mib": int(mp.group(4)),
                "hits": hits,
                "misses": misses,
                "hit_pct": round(100.0 * hits / (hits + misses), 1) if (hits + misses) > 0 else 0.0,
                "evicted": int(mp.group(7)),
                "refused": int(mp.group(8)),
                "failed": int(mp.group(9)),
            }
        md = _DONE_RE.search(line)
        if md:
            loop_period = int(md.group(9)) if md.group(9) else None
            budget_cut = md.group(10) or ""
            rounds_n = int(md.group(11))
            acc, dra = int(md.group(12)), int(md.group(13))
            recent_done.append({
                "req_id": md.group(1),
                "id": md.group(1)[-10:],
                "prompt": int(md.group(2)),
                "cached": int(md.group(3)),
                "thinking": md.group(4) == "True",
                "effort": md.group(5),
                "tokens": int(md.group(6)),
                "sha": md.group(7),
                "finish": md.group(8),
                "loop_period": loop_period,
                "budget_cut": budget_cut,
                "rounds": rounds_n,
                "accepted": acc,
                "drafted": dra,
                "acc_pct": round(100.0 * acc / dra, 1) if dra > 0 else 0.0,
            })
        ms = _SFDISK_RE.search(line)
        if ms:
            sfdisk_last = {
                "event": ms.group(1),
                "result": ms.group(2),
                "tokens": int(ms.group(3)),
                "bytes": int(ms.group(4)),
                "ms": int(ms.group(5)),
            }
        if _SFDISK_FAIL_RE.search(line) or (_ERR_RE.search(line) and not line.startswith("info: prompt cache:") and not line.startswith("info: sf-disk:")):
            log_issues.append({"source": "rank0", "line": line})

    for line in rank1_lines:
        mc = _COLL_RE.search(line)
        if mc and int(mc.group(4)) > coll["host"]:
            coll["host"] = int(mc.group(4))
        if _SFDISK_FAIL_RE.search(line) or (_ERR_RE.search(line) and not line.startswith("info: prompt cache:") and not line.startswith("info: sf-disk:")):
            log_issues.append({"source": "rank1", "line": line})

    return {
        "collectives": coll,
        "prompt_cache": pcache,
        "recent_done_chrono": recent_done,
        "sfdisk_last": sfdisk_last,
        "log_issues": log_issues[-40:][::-1],
    }


# ---------------------------------------------------------------------------
# Background Telemetry Collector
# ---------------------------------------------------------------------------

class ClusterCollector:
    def __init__(
        self,
        node0_ssh: str,
        interval_s: float,
        relay_url: str,
        db_path: str | Path = DEFAULT_DB_PATH,
        tz_name: str = DEFAULT_TZ,
    ) -> None:
        self.node0_ssh = node0_ssh
        self.interval_s = max(1.0, interval_s)
        self.relay_url = relay_url.strip()
        self.ssh_ctrl = f"/tmp/sf-mon-ssh-{os.getuid()}-%r@%h:%p"
        self.usage = UsageStore(db_path, tz_name=tz_name, commit_interval_s=15.0)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition(self._lock)

        self._tick = 0
        self._last_tick_ts = 0.0
        self._seeded_requests = False
        self._prefill_started_at: float | None = None
        self._prefill_key: tuple[int, int] | None = None
        self._prefill_samples: deque[tuple[float, int]] = deque(maxlen=16)
        self._last_prefill_tok_s: float = 0.0
        self._last_prefill_at: float | None = None
        self._prev_cpu: dict[str, list[int]] = {}
        self._prev_rdma: dict[str, tuple[float, dict[str, tuple[int, int, int]]]] = {}
        self._lost_events: deque[tuple[float, str, int]] = deque(maxlen=60)
        self._prev_pcache_failed: int | None = None
        self._pcache_fail_events: deque[tuple[float, int]] = deque(maxlen=60)

        self._kernel_logs: dict[str, list[str]] = {"node1": [], "node0": []}
        self._rank_logs: dict[str, list[str]] = {"rank0": [], "rank1": []}
        self._relay_status: dict[str, Any] = {"url": self.relay_url, "checked_at": 0.0, "ok": None, "status": "unchecked", "ms": 0}
        self._proxy_lan_ok: bool | None = None

        self.history: deque[dict[str, Any]] = deque(maxlen=180)
        self.latest: dict[str, Any] = {"status": "initializing", "ts": time.time()}
        self._seq = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, name="sf-collector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=3)
        self.usage.close()

    def set_interval(self, seconds: float) -> float:
        clamped = round(max(0.5, min(60.0, float(seconds))), 1)
        with self._cond:
            self.interval_s = clamped
            if isinstance(self.latest, dict):
                snap = dict(self.latest)
                snap["interval_s"] = clamped
                self.latest = snap
                self._seq += 1
                self._cond.notify_all()
        self._wake.set()
        return clamped

    def _compute_cpu_pct(self, key: str, cur: list[int]) -> float:
        prev = self._prev_cpu.get(key)
        self._prev_cpu[key] = cur
        if not prev or len(cur) < 4 or len(prev) < 4:
            return 0.0
        dt = sum(cur) - sum(prev)
        didle = (cur[3] + (cur[4] if len(cur) > 4 else 0)) - (prev[3] + (prev[4] if len(prev) > 4 else 0))
        if dt <= 0:
            return 0.0
        return round(max(0.0, min(100.0, 100.0 * (dt - didle) / dt)), 1)

    def _annotate_rdma_rates(self, node_key: str, now: float, rails: list[dict[str, Any]]) -> dict[str, Any]:
        prev_pair = self._prev_rdma.get(node_key)
        cur_map = {r["dev"]: (r["rx_bytes"], r["tx_bytes"], r["rx_lost_frames"]) for r in rails}
        self._prev_rdma[node_key] = (now, cur_map)

        tot_rx_gbps = 0.0
        tot_tx_gbps = 0.0
        tot_lost = 0
        tot_lost_delta = 0
        dt = (now - prev_pair[0]) if prev_pair else 0.0
        prev_map = prev_pair[1] if prev_pair else {}

        for r in rails:
            tot_lost += r["rx_lost_frames"]
            pr = prev_map.get(r["dev"])
            if pr and dt > 0.2:
                drx = max(0, r["rx_bytes"] - pr[0])
                dtx = max(0, r["tx_bytes"] - pr[1])
                dlost = max(0, r["rx_lost_frames"] - pr[2])
                r["rx_gbps"] = round(drx * 8.0 / (dt * 1e9), 2)
                r["tx_gbps"] = round(dtx * 8.0 / (dt * 1e9), 2)
                r["lost_delta"] = dlost
                tot_rx_gbps += r["rx_gbps"]
                tot_tx_gbps += r["tx_gbps"]
                tot_lost_delta += dlost
                if dlost > 0:
                    self._lost_events.append((now, f"{node_key}:{r['dev']}", dlost))
            else:
                r["rx_gbps"] = 0.0
                r["tx_gbps"] = 0.0
                r["lost_delta"] = 0

        return {
            "rx_gbps": round(tot_rx_gbps, 2),
            "tx_gbps": round(tot_tx_gbps, 2),
            "total_gbps": round(tot_rx_gbps + tot_tx_gbps, 2),
            "lost_total": tot_lost,
            "lost_delta": tot_lost_delta,
        }

    def _probe_node0(self, want_kernel: bool) -> tuple[dict[str, Any] | None, str]:
        cmd = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=3",
            "-o", "ControlMaster=auto",
            "-o", "ControlPersist=120",
            "-o", f"ControlPath={self.ssh_ctrl}",
            self.node0_ssh,
            f"WANT_KERNEL={'1' if want_kernel else '0'} python3 -",
        ]
        try:
            res = subprocess.run(cmd, input=REMOTE_NODE0_PY, text=True, capture_output=True, timeout=6)
            if res.returncode != 0:
                return None, (res.stderr or f"ssh rc={res.returncode}").strip()
            return json.loads(res.stdout), ""
        except Exception as exc:
            return None, str(exc)

    def _probe_relay_and_proxy(self, node0_lan_ip: str) -> None:
        # Check node0 LAN :8080/health directly from node1 (503 backend_offline/backend_not_ready still means proxy is alive)
        if node0_lan_ip:
            try:
                with urllib.request.urlopen(f"http://{node0_lan_ip}:8080/health", timeout=2.0) as r:
                    self._proxy_lan_ok = (r.status == 200)
            except urllib.error.HTTPError as exc:
                if exc.code == 503:
                    try:
                        body = json.loads(exc.read().decode("utf-8", "replace"))
                        self._proxy_lan_ok = body.get("status") in ("backend_offline", "backend_not_ready")
                    except Exception:
                        self._proxy_lan_ok = False
                else:
                    self._proxy_lan_ok = False
            except Exception:
                self._proxy_lan_ok = False

        if not self.relay_url:
            return
        now = time.time()
        if now - self._relay_status.get("checked_at", 0.0) < 30.0:
            return
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(self.relay_url, timeout=4.0) as r:
                body = r.read().decode("utf-8", "replace")
                ms = round((time.monotonic() - t0) * 1000.0, 1)
                j = json.loads(body) if body.startswith("{") else {}
                self._relay_status = {
                    "url": self.relay_url,
                    "checked_at": now,
                    "ok": (r.status == 200 and j.get("ok", True)),
                    "upstream_online": j.get("upstream_online"),
                    "status": f"HTTP {r.status} (TLS OK)",
                    "ms": ms,
                }
        except Exception as exc:
            self._relay_status = {
                "url": self.relay_url,
                "checked_at": now,
                "ok": False,
                "status": str(exc)[:90],
                "ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

    def _build_alerts(
        self,
        now: float,
        node1: dict[str, Any],
        node0: dict[str, Any] | None,
        node0_err: str,
        llm: dict[str, Any],
        logs_info: dict[str, Any],
    ) -> list[dict[str, str]]:
        alerts: list[dict[str, str]] = []

        def add(sev: str, code: str, title: str, detail: str) -> None:
            alerts.append({"sev": sev, "code": code, "title": title, "detail": detail})

        nodes_to_check: list[tuple[str, dict[str, Any]]] = [("node1", node1)]
        if node0 is None:
            add("crit", "NODE0_UNREACHABLE", "node0 SSH 연결 불가", node0_err or "node0-lan 응답 없음")
        else:
            nodes_to_check.append(("node0", node0))

        # USB4 40G + 40G, RDMA, thermal, and memory checks for every reachable node (never suppress node1 alerts)
        for nm, nd in nodes_to_check:
            u4 = nd.get("usb4") or []
            ok40 = sum(1 for x in u4 if x.get("ok40"))
            if ok40 < 2:
                desc = ", ".join(f"{x['port']}={int(x['rx_gbps'])}G/{int(x['tx_gbps'])}G" for x in u4) or "링크 없음"
                add("crit", f"USB4_{nm.upper()}", f"{nm} USB4 40G+40G 비정상 ({ok40}/2)", f"{desc} — 케이블 접촉/HW 점검 필요")

            # RDMA active check
            rails = nd.get("rdma") or []
            down_rails = [r["dev"] for r in rails if "ACTIVE" not in r.get("state", "")]
            if down_rails:
                add("crit", f"RDMA_DOWN_{nm.upper()}", f"{nm} RDMA 포트 비활성", ", ".join(down_rails))

            # Thermal & Memory checks
            sysd = nd.get("sys") or {}
            th = sysd.get("thermal") or {}
            temp = float(th.get("temp_c", 0) or 0)
            if th.get("thermal_throttled"):
                add("warn", f"THROTTLE_{nm.upper()}", f"{nm} 140W 열 보호 강하 작동 중", f"현재 온도 {temp:.1f}°C")
            elif temp >= 87.0:
                add("crit", f"TEMP_{nm.upper()}", f"{nm} 고온 경고 ({temp:.1f}°C)", f"팬 {th.get('fan_rpm', '?')} RPM")
            elif temp >= 83.0:
                add("warn", f"TEMP_{nm.upper()}", f"{nm} 온도 상승 ({temp:.1f}°C)", f"팬 {th.get('fan_rpm', '?')} RPM")

            if float(sysd.get("cma_free_gib", 0)) > 0.5:
                add("warn", f"KHO_{nm.upper()}", f"{nm} CmaFree={sysd['cma_free_gib']} GiB", "GRUB에 kho=off 확인 필요")
            if float(sysd.get("non_cma_avail_gib", 99)) < 2.0:
                add("warn", f"MEM_{nm.upper()}", f"{nm} 실가용 RAM 부족 ({sysd['non_cma_avail_gib']} GiB)", "OOM 주의")
            if not sysd.get("h2h_applied"):
                add("warn", f"H2H_{nm.upper()}", f"{nm} SMU H2H 미적용", "sudo gtr9-usb4-h2h apply 권장")

        # Active RDMA rx_lost_frames in last 60s
        recent_lost = [e for e in self._lost_events if (now - e[0]) <= 60.0]
        if recent_lost:
            by_dev: dict[str, int] = {}
            for _, dev, cnt in recent_lost:
                by_dev[dev] = by_dev.get(dev, 0) + cnt
            detail = ", ".join(f"{k} (+{v})" for k, v in by_dev.items())
            add("crit", "RDMA_LOST_ACTIVE", "RDMA 프레임 유실 증가 중 (최근 60초)", detail)
        else:
            tot_lost = (node1.get("rdma_summary", {}).get("lost_total", 0) +
                        (node0.get("rdma_summary", {}).get("lost_total", 0) if node0 else 0))
            if tot_lost > 0:
                add("info", "RDMA_LOST_HIST", f"부팅 후 누적 RDMA rx_lost_frames: {tot_lost}건 (현재 증가 없음)", "0 증가 유지 중이면 정상 — 지속 증가 시 케이블 점검")

        # Collectives host fallback
        coll = logs_info.get("collectives") or {}
        if coll.get("host", 0) > 0:
            add("crit", "COLL_HOST", f"Collectives host 폴백 발생 ({coll['host']}회)", "USB4/RDMA 대신 호스트 TCP 경유됨")

        # LLM & Proxy health
        if not llm.get("online"):
            add("crit", "LLM_OFFLINE", "StrixFold LLM 서버 응답 없음", "node0 :18080/health 연결 불가 (~/llm.sh status 확인)")
        if node0 is not None and not llm.get("proxy_active"):
            add("warn", "PROXY_DOWN", "node0 HTTPS/API 프록시 비활성", "strixfold-https-proxy.service 확인 필요")
        if self._relay_status.get("url") and self._relay_status.get("ok") is False:
            add("warn", "RELAY_DOWN", "외부 공인 HTTPS 릴레이 응답 없음", f"{self._relay_status['url']}: {self._relay_status['status']}")

        # Prompt cache failures (distinguish recent 60s spikes from historical cumulative count)
        pc = logs_info.get("prompt_cache") or {}
        pc_failed = int(pc.get("failed", 0) or 0)
        pc_refused = int(pc.get("refused", 0) or 0)
        if self._prev_pcache_failed is None:
            self._prev_pcache_failed = pc_failed
        elif pc_failed > self._prev_pcache_failed:
            self._pcache_fail_events.append((now, pc_failed - self._prev_pcache_failed))
            self._prev_pcache_failed = pc_failed
        elif pc_failed < self._prev_pcache_failed:
            self._pcache_fail_events.clear()
            self._prev_pcache_failed = pc_failed

        recent_pc_fail = [e for e in self._pcache_fail_events if (now - e[0]) <= 60.0]
        if recent_pc_fail:
            delta = sum(e[1] for e in recent_pc_fail)
            add("warn", "PCACHE_FAIL_ACTIVE", f"Prompt Cache 복원 실패 증가 중 (+{delta}건 / 최근 60초)", f"누적 failed={pc_failed}, refused={pc_refused}")
        elif pc_failed > 0:
            add("info", "PCACHE_FAIL_HIST", f"누적 Prompt Cache 복원 실패: {pc_failed}건 (현재 증가 없음)", f"refused={pc_refused} — 풀 자리 충돌 시 sf-disk가 자동 대체 복원")
        if pc_refused > 0:
            add("warn", "PCACHE_REFUSED", f"Prompt Cache 예산 초과 거절 {pc_refused}건", "PROMPT_CACHE_GIB 상향 검토")

        # Log issues
        issues = logs_info.get("log_issues") or []
        if issues:
            add("warn", "RANK_LOG_ERR", f"rank 로그 경고/에러 {len(issues)}건 감지", issues[0]["line"][:120])

        # Sort crit -> warn -> info
        order = {"crit": 0, "warn": 1, "info": 2}
        alerts.sort(key=lambda a: order.get(a["sev"], 9))
        return alerts

    def collect_once(self) -> dict[str, Any]:
        now = time.time()
        self._tick += 1
        want_kernel = (self._tick == 1 or self._tick % 5 == 0)

        # 1. Local node1
        n1_ips = collect_local_ips()
        n1_usb4 = collect_local_usb4()
        n1_rdma = collect_local_rdma()
        n1_sys = collect_local_sys()
        n1_sys["cpu_pct"] = self._compute_cpu_pct("node1", n1_sys.pop("cpu_stat", []))
        n1_rdma_sum = self._annotate_rdma_rates("node1", now, n1_rdma)
        r1 = collect_local_rank1(want_kernel)
        with self._lock:
            if r1["kernel_logs"] is not None:
                self._kernel_logs["node1"] = r1["kernel_logs"]
            self._rank_logs["rank1"] = r1["rank1_log_tail"]

        node1_data = {
            "ips": n1_ips,
            "usb4": n1_usb4,
            "usb4_ok40": sum(1 for x in n1_usb4 if x["ok40"]),
            "rdma": n1_rdma,
            "rdma_summary": n1_rdma_sum,
            "sys": n1_sys,
            "rank_alive": r1["rank1_alive"],
            "run_dir": r1["run_dir"],
        }

        # 2. Remote node0 (1 multiplexed SSH call)
        n0_raw, n0_err = self._probe_node0(want_kernel)
        node0_data: dict[str, Any] | None = None
        llm_health: dict[str, Any] | None = None
        llm_metrics: dict[str, Any] = {}
        proxy_active = False

        if n0_raw is not None:
            n0_sys = n0_raw["sys"]
            n0_sys["cpu_pct"] = self._compute_cpu_pct("node0", n0_sys.pop("cpu_stat", []))
            n0_rdma = n0_raw["rdma"]
            n0_rdma_sum = self._annotate_rdma_rates("node0", now, n0_rdma)
            n0_llm = n0_raw["llm"]
            llm_health = n0_llm.get("llm_health")
            if n0_llm.get("llm_metrics"):
                llm_metrics = parse_prometheus_metrics(n0_llm["llm_metrics"])
            proxy_active = bool(n0_llm.get("proxy_active"))
            with self._lock:
                if n0_llm.get("kernel_logs") is not None:
                    self._kernel_logs["node0"] = n0_llm["kernel_logs"]
                self._rank_logs["rank0"] = n0_llm.get("rank0_log_tail") or []

            node0_data = {
                "ips": n0_raw["ips"],
                "usb4": n0_raw["usb4"],
                "usb4_ok40": sum(1 for x in n0_raw["usb4"] if x["ok40"]),
                "rdma": n0_rdma,
                "rdma_summary": n0_rdma_sum,
                "sys": n0_sys,
                "rank_alive": bool(n0_llm.get("rank0_alive")),
                "run_dir": n0_llm.get("run_dir", ""),
            }

        node0_lan_ip = (node0_data["ips"].get("lan") if node0_data else "") or _rtxt(NODE0_IP_FILE, "")
        self._probe_relay_and_proxy(node0_lan_ip)

        # 3. Parse rank0/rank1 logs + compute rolling counter rates
        with self._lock:
            r0_lines = list(self._rank_logs["rank0"])
            r1_lines = list(self._rank_logs["rank1"])
        logs_info = parse_rank_logs(r0_lines, r1_lines)

        live_dec = 0.0
        live_pre = 0.0
        if llm_health and isinstance(llm_health.get("live"), dict):
            live_dec = float(llm_health["live"].get("decode_tokens_per_second", 0.0) or 0.0)
            live_pre = float(llm_health["live"].get("prefill_tokens_per_second", 0.0) or 0.0)

        if node0_data is not None:
            self.usage.record_requests(
                logs_info["recent_done_chrono"],
                ts=now,
                is_initial_seed=not self._seeded_requests,
            )
            self._seeded_requests = True

        n0_th = (node0_data["sys"]["thermal"] if node0_data else {})
        n1_th = node1_data["sys"]["thermal"]
        llm_online = llm_health is not None and llm_health.get("status") == "ok"
        llm_warming = bool((llm_health or {}).get("warming", False))
        live_conns = int(((llm_health or {}).get("live") or {}).get("connections", 0))
        running_cnt = int(llm_metrics.get("requests_running", 0) or live_conns)
        gpu_max = max(int(n0_th.get("gpu_busy", 0) or 0), int(n1_th.get("gpu_busy", 0) or 0))

        raw_pp = ((llm_health or {}).get("live") or {}).get("prefill_progress") if llm_online else None
        prefill_progress: dict[str, Any] | None = None
        display_pre = live_pre
        if isinstance(raw_pp, dict) and int(raw_pp.get("total", 0) or 0) > 0:
            pp_total = int(raw_pp["total"])
            pp_done = min(int(raw_pp.get("done", 0) or 0), pp_total)
            pp_cached = min(int(raw_pp.get("cached", 0) or 0), pp_total)
            cur_key = (pp_total, pp_cached)
            if (
                self._prefill_key != cur_key
                or self._prefill_started_at is None
                or (self._prefill_samples and pp_done < self._prefill_samples[-1][1])
            ):
                self._prefill_key = cur_key
                self._prefill_started_at = now
                self._prefill_samples.clear()
            if not self._prefill_samples or pp_done > self._prefill_samples[-1][1]:
                self._prefill_samples.append((now, pp_done))
            elapsed = round(now - self._prefill_started_at, 1)

            # Wait >= 1.8s warmup before showing rate & ETA (suppresses noisy short-window 4k+ spikes),
            # then use a ~10s rolling window over chunk advances so deep contexts reflect current speed.
            stable_rate = 0.0
            if elapsed >= 1.8:
                hi_t, hi_d = self._prefill_samples[-1]
                lo_t, lo_d = self._prefill_samples[0]
                for st, sd in self._prefill_samples:
                    if hi_t - st <= 10.5:
                        lo_t, lo_d = st, sd
                        break
                if (hi_t - lo_t) >= 1.8 and hi_d > lo_d:
                    stable_rate = round((hi_d - lo_d) / (hi_t - lo_t), 1)
                elif live_pre > 0.0:
                    stable_rate = round(live_pre, 1)

            display_pre = stable_rate if stable_rate > 0.0 else (round(live_pre, 1) if live_pre > 0.0 else 0.0)
            if display_pre > 0.0:
                self._last_prefill_tok_s = display_pre
                self._last_prefill_at = now
            pp_rem = max(0, pp_total - pp_done)
            eta_s = round(pp_rem / stable_rate, 1) if stable_rate > 1.0 else None
            prefill_active = ((pp_total - pp_cached) >= 4096) or (elapsed >= 1.5)
            prefill_elapsed_s = elapsed if prefill_active else 0.0
            if prefill_active:
                prefill_progress = {
                    "active": True,
                    "exact": True,
                    "done": pp_done,
                    "total": pp_total,
                    "cached": pp_cached,
                    "pct": round(100.0 * pp_done / pp_total, 1),
                    "rate_tok_s": stable_rate,
                    "eta_s": eta_s,
                    "elapsed_s": elapsed,
                }
        elif live_pre > 0.0:
            self._prefill_key = None
            self._prefill_samples.clear()
            self._last_prefill_tok_s = round(live_pre, 1)
            self._last_prefill_at = now
            self._prefill_started_at = None
            prefill_active = False
            prefill_elapsed_s = 0.0
        elif (
            llm_online
            and not llm_warming
            and running_cnt > 0
            and live_dec <= 0.0
            and (gpu_max >= 30 or self._prefill_started_at is not None)
        ):
            self._prefill_key = None
            self._prefill_samples.clear()
            if self._prefill_started_at is None:
                self._prefill_started_at = now
            # Fallback heuristic when server has no prefill_progress field: surface only >= 1.5s
            prefill_active = (now - self._prefill_started_at) >= 1.5
            prefill_elapsed_s = round(now - self._prefill_started_at, 1) if prefill_active else 0.0
        else:
            self._prefill_key = None
            self._prefill_samples.clear()
            self._prefill_started_at = None
            prefill_active = False
            prefill_elapsed_s = 0.0

        llm_summary: dict[str, Any] = {
            "online": llm_online,
            "status": (llm_health or {}).get("status", "offline"),
            "model": (llm_health or {}).get("model", "-"),
            "max_batch_size": (llm_health or {}).get("max_batch_size", 0),
            "context_length": (llm_health or {}).get("context_length", 0),
            "warming": llm_warming,
            "live_decode_tok_s": round(live_dec, 1),
            "live_prefill_tok_s": round(display_pre, 1),
            "prefill_active": prefill_active,
            "prefill_elapsed_s": prefill_elapsed_s,
            "prefill_progress": prefill_progress,
            "last_prefill_tok_s": self._last_prefill_tok_s,
            "last_prefill_at": round(self._last_prefill_at, 1) if self._last_prefill_at else None,
            "live_connections": live_conns,
            "live_waiting": int(((llm_health or {}).get("live") or {}).get("waiting", 0)),
            "proxy_active": proxy_active,
            "proxy_lan_ok": self._proxy_lan_ok,
            "metrics": llm_metrics,
            "collectives": logs_info["collectives"],
            "prompt_cache": logs_info["prompt_cache"],
            "sfdisk_last": logs_info["sfdisk_last"],
            "recent_done": self.usage.query_recent_requests(limit=50),
        }

        alerts = self._build_alerts(now, node1_data, node0_data, n0_err, llm_summary, logs_info)
        has_crit = any(a["sev"] == "crit" for a in alerts)
        has_warn = any(a["sev"] == "warn" for a in alerts)
        overall = "crit" if has_crit else ("warn" if has_warn else "ok")

        # History point (compact)
        dt_tick = (now - self._last_tick_ts) if self._last_tick_ts > 0 else self.interval_s
        self._last_tick_ts = now
        total_pwr = float(n0_th.get("power_w", 0.0) or 0.0) + float(n1_th.get("power_w", 0.0) or 0.0)
        run_id = ((node0_data or {}).get("run_dir") or node1_data.get("run_dir") or "").strip()
        if llm_summary["online"] and llm_metrics:
            self.usage.record_tick(
                ts=now,
                dt_s=dt_tick,
                run_id=run_id,
                requests=llm_metrics.get("requests_completed", 0),
                prompt_tokens=llm_metrics.get("prompt_tokens_total", 0),
                gen_tokens=llm_metrics.get("generation_tokens_total", 0),
                mtp_accepted=llm_metrics.get("mtp_accepted_total", 0),
                mtp_drafted=llm_metrics.get("mtp_drafted_total", 0),
                decode_seconds=llm_metrics.get("decode_seconds_sum", 0.0),
                prefill_seconds=llm_metrics.get("prefill_seconds_sum", 0.0),
                live_decode_tps=llm_summary["live_decode_tok_s"],
                live_prefill_tps=llm_summary["live_prefill_tok_s"],
                total_power_w=total_pwr,
            )
        else:
            # Still record idle power energy into the current hour bucket
            self.usage.record_tick(
                ts=now, dt_s=dt_tick, run_id="",
                requests=0, prompt_tokens=0, gen_tokens=0,
                mtp_accepted=0, mtp_drafted=0, decode_seconds=0.0, prefill_seconds=0.0,
                live_decode_tps=0.0, live_prefill_tps=0.0, total_power_w=total_pwr,
            )
        usage_summary = self.usage.query_summary(max_age_s=10.0)

        hist_pt = {
            "t": round(now, 1),
            "dec": llm_summary["live_decode_tok_s"],
            "pre": llm_summary["live_prefill_tok_s"],
            "run": llm_metrics.get("requests_running", 0),
            "wait": llm_metrics.get("requests_waiting", 0),
            "n0_gpu": n0_th.get("gpu_busy", 0),
            "n1_gpu": n1_th.get("gpu_busy", 0),
            "n0_pwr": n0_th.get("power_w", 0.0),
            "n1_pwr": n1_th.get("power_w", 0.0),
            "n0_tmp": n0_th.get("temp_c", 0.0),
            "n1_tmp": n1_th.get("temp_c", 0.0),
            "n0_rpm": n0_th.get("fan_rpm", 0),
            "n1_rpm": n1_th.get("fan_rpm", 0),
            "rdma_gbps": round(
                node1_data["rdma_summary"]["total_gbps"], 2
            ),
            "rdma_lost_d": node1_data["rdma_summary"]["lost_delta"] + (node0_data["rdma_summary"]["lost_delta"] if node0_data else 0),
        }

        snap = {
            "ts": round(now, 2),
            "timezone": self.usage.tz_name,
            "overall": overall,
            "interval_s": self.interval_s,
            "alerts": alerts,
            "node0": node0_data,
            "node0_err": n0_err,
            "node1": node1_data,
            "llm": llm_summary,
            "usage_summary": usage_summary,
            "relay": self._relay_status,
            "log_counts": {
                "rank0_issues": sum(1 for x in logs_info["log_issues"] if x["source"] == "rank0"),
                "rank1_issues": sum(1 for x in logs_info["log_issues"] if x["source"] == "rank1"),
                "kernel1": len(self._kernel_logs["node1"]),
                "kernel0": len(self._kernel_logs["node0"]),
            },
        }

        with self._cond:
            self.history.append(hist_pt)
            self.latest = snap
            self._seq += 1
            self._cond.notify_all()
        return snap

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.collect_once()
            except Exception as exc:
                sys.stderr.write(f"[monitor] collector error: {exc}\n")
                sys.stderr.flush()
            dt = time.monotonic() - t0
            with self._lock:
                iv = self.interval_s
            wait = max(0.15, iv - dt)
            self._wake.wait(wait)
            self._wake.clear()

    def get_snapshot_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "snapshot": self.latest,
                "history": list(self.history),
            }

    def get_snapshot_with_seq(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            return self._seq, {
                "snapshot": self.latest,
                "history": list(self.history),
            }

    def wait_next(self, last_seq: int, timeout: float = 10.0) -> tuple[int, dict[str, Any] | None]:
        with self._cond:
            if self._seq == last_seq and not self._stop.is_set():
                self._cond.wait(timeout=timeout)
            if self._stop.is_set() or self._seq == last_seq:
                return self._seq, None
            return self._seq, {"snapshot": self.latest, "history": list(self.history)[-1:]}

    def get_logs(self, source: str) -> list[dict[str, str]]:
        def mk(src: str, line: str) -> dict[str, str]:
            return {"source": src, "level": classify_log_line(src, line), "line": line}

        with self._lock:
            if source == "rank0":
                return [mk("rank0", l) for l in self._rank_logs["rank0"]]
            if source == "rank1":
                return [mk("rank1", l) for l in self._rank_logs["rank1"]]
            if source == "kernel1":
                return [mk("kernel:node1", l) for l in self._kernel_logs["node1"]]
            if source == "kernel0":
                return [mk("kernel:node0", l) for l in self._kernel_logs["node0"]]
            # Default: combined alerts & errors (strictly capped)
            out: list[dict[str, str]] = []
            for a in self.latest.get("alerts") or []:
                out.append(mk(a["sev"].upper(), f"[{a['code']}] {a['title']} — {a['detail']}"))
            for src_nm, lines in (("rank0", self._rank_logs["rank0"]), ("rank1", self._rank_logs["rank1"])):
                for l in lines:
                    if _ERR_RE.search(l) and not l.startswith("info: prompt cache:") and not l.startswith("info: sf-disk:"):
                        out.append(mk(src_nm, l))
            for kn, lines in (("kernel:node1", self._kernel_logs["node1"][-20:]), ("kernel:node0", self._kernel_logs["node0"][-20:])):
                for l in lines:
                    out.append(mk(kn, l))
            return out[-120:]


# ---------------------------------------------------------------------------
# HTTP Server
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _json_dumps(obj: Any, **kwargs: Any) -> str:
    return json.dumps(_sanitize_json(obj), allow_nan=False, **kwargs)


def make_handler(
    collector: ClusterCollector,
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    ca_crt: Path = DEFAULT_CA_CRT,
):
    html_cache: dict[str, Any] = {"mtime": -1, "data": b""}
    html_lock = threading.Lock()
    bundle_dir = Path(bundle_dir)
    ca_crt = Path(ca_crt)

    def _get_html() -> bytes:
        st = HTML_PATH.stat()
        with html_lock:
            if html_cache["mtime"] != st.st_mtime_ns:
                html_cache["data"] = HTML_PATH.read_bytes()
                html_cache["mtime"] = st.st_mtime_ns
            return html_cache["data"]

    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30.0

        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet access log

        def _send_bytes(
            self,
            code: int,
            ctype: str,
            data: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _send_file_stream(self, file_path: Path, ctype: str, attachment_name: str | None = None) -> None:
            size = file_path.stat().st_size
            self.connection.settimeout(300.0)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            if attachment_name:
                self.send_header("Content-Disposition", f'attachment; filename="{attachment_name}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            with file_path.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def _monitor_base_url(self) -> str:
            proto = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip().lower()
            if proto not in ("http", "https"):
                proto = "http"
            host = (self.headers.get("Host") or "").strip()
            if host and re.match(r"^[0-9A-Za-z.\-:\[\]]{1,128}$", host):
                return f"{proto}://{host}"
            with collector._lock:
                snap = collector.latest if isinstance(collector.latest, dict) else {}
            n1_ip = (((snap.get("node1") or {}).get("ips") or {}).get("lan") or "127.0.0.1").strip()
            port = self.server.server_address[1]
            return f"{proto}://{n1_ip}:{port}"

        def _active_serving(self) -> dict[str, Any]:
            with collector._lock:
                snap = collector.latest if isinstance(collector.latest, dict) else {}
            return detect_active_serving(snap, collector.relay_url)

        def do_POST(self) -> None:
            parts = urlsplit(self.path)
            if parts.path == "/api/config":
                try:
                    n = int(self.headers.get("Content-Length", "0") or "0")
                    raw = self.rfile.read(min(n, 4096)) if n > 0 else b"{}"
                    data = json.loads(raw.decode("utf-8", "replace"))
                    if "interval_s" in data:
                        new_iv = collector.set_interval(float(data["interval_s"]))
                    else:
                        with collector._lock:
                            new_iv = collector.interval_s
                    body = _json_dumps({"ok": True, "interval_s": new_iv}).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                except Exception as exc:
                    body = _json_dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self._send_bytes(400, "application/json; charset=utf-8", body)
                return
            self._send_bytes(404, "application/json", b'{"error":"not found"}\n')

        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            path = parts.path
            try:
                if path in ("/", "/index.html"):
                    html = _get_html()
                    self._send_bytes(200, "text/html; charset=utf-8", html)
                    return

                if path == "/health":
                    self._send_bytes(200, "application/json", b'{"ok":true}\n')
                    return

                if path == "/api/snapshot":
                    body = _json_dumps(collector.get_snapshot_payload(), ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if path == "/api/logs":
                    qs = parse_qs(parts.query)
                    src = (qs.get("source") or ["alerts"])[0]
                    rows = collector.get_logs(src)
                    body = _json_dumps({"source": src, "lines": rows}, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if path == "/api/usage":
                    qs = parse_qs(parts.query)
                    gran = (qs.get("granularity") or ["daily"])[0]
                    lim_s = (qs.get("limit") or [""])[0]
                    lim = int(lim_s) if lim_s.isdigit() else None
                    data = collector.usage.query_usage(gran, limit=lim)
                    body = _json_dumps(data, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if path == "/api/requests":
                    qs = parse_qs(parts.query)
                    lim_s = (qs.get("limit") or ["100"])[0]
                    lim = int(lim_s) if lim_s.isdigit() else 100
                    rows = collector.usage.query_recent_requests(limit=lim)
                    body = _json_dumps({"count": len(rows), "requests": rows}, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if path == "/api/usage.csv":
                    qs = parse_qs(parts.query)
                    gran = (qs.get("granularity") or ["daily"])[0]
                    data = collector.usage.query_usage(gran, limit=366)
                    lines = ["period,requests,prompt_tokens,gen_tokens,total_tokens,avg_decode_tps,avg_prefill_tps,peak_decode_tps,mtp_accept_pct,energy_kwh"]
                    for b in data["buckets"]:
                        lines.append(
                            f"{b['period']},{b['requests']},{b['prompt_tokens']},{b['gen_tokens']},{b['total_tokens']},"
                            f"{b['avg_decode_tps']},{b['avg_prefill_tps']},{b['peak_decode_tps']},{b['mtp_accept_pct']},{b['energy_kwh']}"
                        )
                    raw_csv = ("\ufeff" + "\n".join(lines) + "\n").encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="strixfold-usage-{data["granularity"]}.csv"')
                    self.send_header("Content-Length", str(len(raw_csv)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw_csv)
                    return

                if path == "/api/setup/info":
                    payload = {
                        "serving": self._active_serving(),
                        "manifest": load_bundle_manifest(bundle_dir),
                        "ca_crt_available": ca_crt.is_file(),
                        "monitor_base_url": self._monitor_base_url(),
                        "api_key_placeholder": API_KEY_PLACEHOLDER,
                    }
                    body = _json_dumps(payload, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(200, "application/json; charset=utf-8", body)
                    return

                if path == "/api/setup/models.json":
                    qs = parse_qs(parts.query)
                    proto = (qs.get("proto") or ["http"])[0]
                    text_only = (qs.get("text_only") or ["0"])[0].lower() in ("1", "true", "yes")
                    custom_ip = (qs.get("ip") or [""])[0]
                    want_dl = (qs.get("download") or ["0"])[0].lower() in ("1", "true", "yes")
                    models_obj = build_models_json(
                        self._active_serving(),
                        proto=proto,
                        text_only=text_only,
                        custom_ip=custom_ip,
                    )
                    body = (_json_dumps(models_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                    hdrs = {"Content-Disposition": 'attachment; filename="models.json"'} if want_dl else None
                    self._send_bytes(200, "application/json; charset=utf-8", body, extra_headers=hdrs)
                    return

                if path == "/api/setup/ca.crt":
                    if not ca_crt.is_file():
                        self._send_bytes(404, "application/json", b'{"error":"ca.crt not available"}\n')
                        return
                    self._send_bytes(
                        200,
                        "application/x-x509-ca-cert",
                        ca_crt.read_bytes(),
                        extra_headers={"Content-Disposition": 'attachment; filename="strixfold-ca.crt"'},
                    )
                    return

                if path == "/api/setup/install.sh":
                    qs = parse_qs(parts.query)
                    os_key = (qs.get("os") or ["linux-x64"])[0]
                    proto = (qs.get("proto") or ["http"])[0]
                    text_only = (qs.get("text_only") or ["0"])[0].lower() in ("1", "true", "yes")
                    custom_ip = (qs.get("ip") or [""])[0]
                    script = render_install_sh(
                        self._monitor_base_url(),
                        os_key=os_key,
                        proto=proto,
                        text_only=text_only,
                        custom_ip=custom_ip,
                    )
                    self._send_bytes(200, "text/x-shellscript; charset=utf-8", script.encode("utf-8"))
                    return

                if path == "/api/setup/install.ps1":
                    qs = parse_qs(parts.query)
                    proto = (qs.get("proto") or ["http"])[0]
                    text_only = (qs.get("text_only") or ["0"])[0].lower() in ("1", "true", "yes")
                    custom_ip = (qs.get("ip") or [""])[0]
                    script = render_install_ps1(
                        self._monitor_base_url(),
                        proto=proto,
                        text_only=text_only,
                        custom_ip=custom_ip,
                    ).replace("\n", "\r\n")
                    self._send_bytes(200, "text/plain; charset=utf-8", script.encode("utf-8"))
                    return

                if path.startswith("/api/setup/download/"):
                    raw_name = unquote(path[len("/api/setup/download/"):])
                    target = resolve_download_path(bundle_dir, raw_name)
                    if target is None:
                        self._send_bytes(404, "application/json", b'{"error":"bundle file not found"}\n')
                        return
                    name = target.name
                    if name.endswith(".tar.gz"):
                        ctype, att = "application/gzip", name
                    elif name.endswith(".zip"):
                        ctype, att = "application/zip", name
                    elif name.endswith(".json"):
                        ctype, att = "application/json; charset=utf-8", None
                    else:
                        ctype, att = "text/plain; charset=utf-8", None
                    self._send_file_stream(target, ctype, attachment_name=att)
                    return

                if path == "/api/stream":
                    self.connection.settimeout(60.0)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    # Initial full history burst
                    seq, init_payload = collector.get_snapshot_with_seq()
                    init_msg = f"event: init\ndata: {_json_dumps(init_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(init_msg)
                    self.wfile.flush()
                    while not collector._stop.is_set():
                        seq, delta = collector.wait_next(seq, timeout=15.0)
                        if collector._stop.is_set():
                            break
                        if delta is None:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        msg = f"event: tick\ndata: {_json_dumps(delta, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                    return

                self._send_bytes(404, "application/json", b'{"error":"not found"}\n')
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except Exception as exc:
                try:
                    err = _json_dumps({"error": str(exc)}).encode("utf-8")
                    self._send_bytes(500, "application/json", err)
                except Exception:
                    pass

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="StrixFold 2-Node Real-Time Monitoring Dashboard")
    parser.add_argument("--host", default=os.environ.get("STRIXFOLD_DASH_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("STRIXFOLD_DASH_PORT", "8899")))
    parser.add_argument("--node0", default=os.environ.get("STRIXFOLD_NODE0_SSH", "node0-lan"))
    parser.add_argument("--interval", type=float, default=float(os.environ.get("STRIXFOLD_DASH_INTERVAL", "2.0")))
    parser.add_argument("--relay-url", default=os.environ.get("STRIXFOLD_RELAY_URL", ""))
    parser.add_argument("--db", default=os.environ.get("STRIXFOLD_DASH_DB", str(DEFAULT_DB_PATH)))
    parser.add_argument("--tz", default=os.environ.get("STRIXFOLD_DASH_TZ", DEFAULT_TZ))
    parser.add_argument("--bundle-dir", default=os.environ.get("STRIXFOLD_PI_BUNDLE_DIR", str(DEFAULT_BUNDLE_DIR)))
    parser.add_argument("--ca-crt", default=os.environ.get("STRIXFOLD_CA_CRT", str(DEFAULT_CA_CRT)))
    args = parser.parse_args()

    collector = ClusterCollector(args.node0, args.interval, args.relay_url, db_path=args.db, tz_name=args.tz)
    # Run initial synchronous probe so first page load has real data immediately
    collector.collect_once()
    collector.start()

    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.daemon_threads = True
    httpd = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(collector, bundle_dir=Path(args.bundle_dir), ca_crt=Path(args.ca_crt)),
    )
    lan_ip = collect_local_ips().get("lan", "127.0.0.1")
    print(f"[strixfold-dashboard] listening on http://{args.host}:{args.port} (LAN: http://{lan_ip}:{args.port})", flush=True)

    def _on_signal(signum: int, _frame: Any) -> None:
        # Never acquire locks/condvars inside a signal handler (can deadlock if the interrupted thread holds them).
        collector._stop.set()
        collector._wake.set()
        def _shutdown() -> None:
            with collector._cond:
                collector._cond.notify_all()
            httpd.shutdown()
        threading.Thread(target=_shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        collector.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
