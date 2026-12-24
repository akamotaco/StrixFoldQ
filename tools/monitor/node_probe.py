#!/usr/bin/env python3
"""Shared stdlib-only node telemetry probe for StrixFold monitoring dashboard.

Imported directly by dashboard_server.py for local node1 collection, and piped over
persistent SSH ControlMaster to node0 (`WANT_KERNEL=0|1 python3 -`) so both nodes
run a single source of truth with identical JSON schemas.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


def rtxt(p: str | Path, default: str = "") -> str:
    try:
        return Path(p).read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return default


def collect_ips() -> dict[str, Any]:
    res: dict[str, Any] = {}
    all_if: list[dict[str, str]] = []
    try:
        out = subprocess.check_output(["ip", "-4", "-o", "addr", "show"], text=True, timeout=2)
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 4:
                iface, cidr = parts[1], parts[3]
                ip = cidr.split("/")[0]
                if iface == "lo":
                    continue
                all_if.append({"iface": iface, "ip": ip, "cidr": cidr})
                if ip.startswith("10.42."):
                    res["direct_10g"] = ip
                elif ip.startswith("192.168.240."):
                    res["rdma_tbv"] = ip
                elif ip.startswith("10.40."):
                    res.setdefault("usb4_tcp", []).append(ip)
                elif "lan" not in res:
                    res["lan"] = ip
    except Exception:
        pass
    res["interfaces"] = all_if
    return res


def collect_usb4() -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for d in sorted(glob.glob("/sys/bus/thunderbolt/devices/*-*")):
        rs = rtxt(f"{d}/rx_speed")
        if not rs:
            continue
        rl = rtxt(f"{d}/rx_lanes")
        ts = rtxt(f"{d}/tx_speed")
        tl = rtxt(f"{d}/tx_lanes")
        ok40 = (rs == "20.0 Gb/s" and rl == "2" and ts == "20.0 Gb/s" and tl == "2")
        try:
            rx_g = float(rs.split()[0]) * int(rl)
            tx_g = float(ts.split()[0]) * int(tl)
        except Exception:
            rx_g, tx_g = 0.0, 0.0
        links.append({
            "port": os.path.basename(d),
            "rx_speed": rs, "rx_lanes": rl, "rx_gbps": rx_g,
            "tx_speed": ts, "tx_lanes": tl, "tx_gbps": tx_g,
            "ok40": ok40,
        })
    return links


def collect_rdma() -> list[dict[str, Any]]:
    rails: list[dict[str, Any]] = []
    for d in sorted(glob.glob("/sys/class/infiniband/usb4_rdma*")):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        hc = f"{d}/ports/1/hw_counters"

        def rint(p: str) -> int:
            try:
                return int(rtxt(p, "0") or "0")
            except Exception:
                return 0

        rails.append({
            "dev": name,
            "state": rtxt(f"{d}/ports/1/state"),
            "rate": rtxt(f"{d}/ports/1/rate"),
            "node_desc": rtxt(f"{d}/node_desc"),
            "rx_bytes": rint(f"{hc}/rx_bytes"),
            "tx_bytes": rint(f"{hc}/tx_bytes"),
            "rx_frames": rint(f"{hc}/rx_frames"),
            "tx_frames": rint(f"{hc}/tx_frames"),
            "rx_lost_frames": rint(f"{hc}/rx_lost_frames"),
        })
    return rails


def collect_sys() -> dict[str, Any]:
    mem: dict[str, int] = {}
    for line in rtxt("/proc/meminfo").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "CmaFree", "SwapTotal", "SwapFree"):
                mem[k] = int(v.strip().split()[0])
    mem_total_gib = mem.get("MemTotal", 0) / 1048576.0
    cma_free_gib = mem.get("CmaFree", 0) / 1048576.0
    non_cma_avail_gib = max(0.0, (mem.get("MemAvailable", 0) - mem.get("CmaFree", 0)) / 1048576.0)

    gtt_used = gtt_total = 0
    drm_dev = ""
    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        u = rtxt(f"{d}/mem_info_gtt_used")
        t = rtxt(f"{d}/mem_info_gtt_total")
        if u and t:
            gtt_used, gtt_total = int(u), int(t)
            drm_dev = d
            break
    if not drm_dev:
        for d in sorted(glob.glob("/sys/class/drm/card*/device")):
            if os.path.exists(f"{d}/gpu_busy_percent"):
                drm_dev = d
                break
    drm_dev = drm_dev or "/sys/class/drm/card0/device"

    cpu_stat: list[int] = []
    for line in rtxt("/proc/stat").splitlines():
        if line.startswith("cpu "):
            cpu_stat = [int(x) for x in line.split()[1:9]]
            break
    loadavg = rtxt("/proc/loadavg").split()[:3]
    uptime_s = float((rtxt("/proc/uptime").split() or ["0"])[0])
    cmdline = rtxt("/proc/cmdline")

    def _read_drm_sclk(dev: str) -> str:
        for l in rtxt(f"{dev}/pp_dpm_sclk").splitlines():
            if "*" in l:
                return l.strip()
        return ""

    tstat: dict[str, Any] = {}
    raw_ts = rtxt("/run/strixfold-thermal/status.json")
    if raw_ts:
        try:
            tstat = json.loads(raw_ts)
        except Exception:
            tstat = {}
    if not tstat or (time.time() - float(tstat.get("updated_at", 0) or 0)) > 15:
        gpu_busy = int(rtxt(f"{drm_dev}/gpu_busy_percent", "0") or "0")
        pwr = 0.0
        gtemp = 0.0
        for hw in glob.glob(f"{drm_dev}/hwmon/hwmon*"):
            p = rtxt(f"{hw}/power1_average")
            if p:
                pwr = int(p) / 1e6
            gt = rtxt(f"{hw}/temp1_input")
            if gt:
                gtemp = int(gt) / 1000.0
        ctemp = 0.0
        fan_rpm = -1
        for hw in glob.glob("/sys/class/hwmon/hwmon*"):
            nm = rtxt(f"{hw}/name")
            if nm == "k10temp":
                ct = rtxt(f"{hw}/temp1_input")
                if ct:
                    ctemp = int(ct) / 1000.0
            elif nm == "it8613":
                fr = rtxt(f"{hw}/fan2_input")
                if fr:
                    fan_rpm = int(fr)
        sclk = _read_drm_sclk(drm_dev)
        tstat.update({
            "power_w": round(pwr, 1), "gpu_busy": gpu_busy,
            "gpu_temp_c": round(gtemp, 1), "cpu_temp_c": round(ctemp, 1),
            "temp_c": round(max(gtemp, ctemp), 1), "sclk": sclk, "fan_rpm": fan_rpm,
        })
    elif str(tstat.get("sclk", "")).strip() in ("", "?"):
        # Older installed thermald may hardcode card0 on a card1 host; backfill gpu_busy and sclk from live drm_dev.
        live_sclk = _read_drm_sclk(drm_dev)
        if live_sclk:
            tstat["sclk"] = live_sclk
        live_busy = rtxt(f"{drm_dev}/gpu_busy_percent")
        if live_busy:
            try:
                tstat["gpu_busy"] = int(live_busy)
            except ValueError:
                pass
    tstat.setdefault("mode", rtxt("/var/lib/strixfold-thermal/mode", "off"))
    tstat.setdefault("bios", rtxt("/sys/class/dmi/id/bios_version", "?"))

    sclk_mhz = 0
    m = re.search(r"(\d+)\s*Mhz", str(tstat.get("sclk", "")), re.IGNORECASE)
    if m:
        sclk_mhz = int(m.group(1))

    return {
        "hostname": os.uname().nodename,
        "kernel": os.uname().release,
        "uptime_s": round(uptime_s, 1),
        "cpu_stat": cpu_stat,
        "loadavg": loadavg,
        "mem_total_gib": round(mem_total_gib, 2),
        "non_cma_avail_gib": round(non_cma_avail_gib, 2),
        "cma_free_gib": round(cma_free_gib, 2),
        "gtt_used_gib": round(gtt_used / 1073741824.0, 2),
        "gtt_total_gib": round(gtt_total / 1073741824.0, 2),
        "amd_iommu_off": ("amd_iommu=off" in cmdline),
        "kho_off": ("kho=off" in cmdline),
        "h2h_applied": os.path.exists("/run/gtr9-usb4-h2h.applied"),
        "thermal": tstat,
        "sclk_mhz": sclk_mhz,
    }


def _collect_rank_runtime(rank: int, want_kernel: bool) -> tuple[str, bool, list[str], list[str] | None]:
    run_dir = ""
    rank_alive = False
    log_tail: list[str] = []
    latest_link = os.path.expanduser("~/tfp/run/serve/latest")
    if os.path.isdir(latest_link):
        run_dir = os.path.realpath(latest_link)
    else:
        runs = sorted(
            [p for p in glob.glob(os.path.expanduser("~/tfp/run/serve/[0-9][0-9][0-9][0-9]*")) if os.path.isdir(p)],
            key=os.path.getmtime,
            reverse=True,
        )
        if runs:
            run_dir = runs[0]
    if run_dir:
        pf = Path(run_dir) / f"rank{rank}.pid"
        if pf.is_file():
            try:
                os.kill(int(pf.read_text().strip()), 0)
                rank_alive = True
            except Exception:
                pass
        lf = Path(run_dir) / f"rank{rank}.log"
        if lf.is_file():
            try:
                sz = lf.stat().st_size
                with open(lf, "rb") as f:
                    if sz > 131072:
                        f.seek(sz - 131072)
                    raw = f.read().decode("utf-8", "replace")
                log_tail = raw.splitlines()[-140:]
            except Exception:
                pass

    kernel_logs: list[str] | None = None
    if want_kernel:
        try:
            out = subprocess.check_output(
                ["journalctl", "-k", "-p", "err..warning", "-n", "35", "--no-pager", "--output=short-iso"],
                text=True, timeout=3, stderr=subprocess.DEVNULL,
            )
            kernel_logs = [l for l in out.splitlines() if l.strip() and not l.startswith("-- ")]
        except Exception:
            kernel_logs = []

    return run_dir, rank_alive, log_tail, kernel_logs


def collect_local_rank1(want_kernel: bool) -> dict[str, Any]:
    run_dir, rank_alive, log_tail, kernel_logs = _collect_rank_runtime(1, want_kernel)
    return {
        "run_dir": run_dir,
        "rank1_alive": rank_alive,
        "rank1_log_tail": log_tail,
        "kernel_logs": kernel_logs,
    }


def collect_llm_and_logs(want_kernel: bool) -> dict[str, Any]:
    llm_health = None
    llm_metrics = ""
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=2.0) as r:
            llm_health = json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        pass
    if llm_health is not None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18080/metrics", timeout=2.0) as r:
                llm_metrics = r.read().decode("utf-8", "replace")
        except Exception:
            pass

    proxy_active = False
    try:
        r = subprocess.run(
            ["systemctl", "--user", "is-active", "strixfold-https-proxy.service"],
            capture_output=True, text=True, timeout=2,
        )
        proxy_active = (r.stdout.strip() == "active")
    except Exception:
        pass

    run_dir, rank_alive, log_tail, kernel_logs = _collect_rank_runtime(0, want_kernel)
    return {
        "llm_health": llm_health,
        "llm_metrics": llm_metrics,
        "proxy_active": proxy_active,
        "run_dir": run_dir,
        "rank0_alive": rank_alive,
        "rank0_log_tail": log_tail,
        "kernel_logs": kernel_logs,
    }


if __name__ == "__main__":
    want_k = (os.environ.get("WANT_KERNEL") == "1")
    out = {
        "ts": time.time(),
        "ips": collect_ips(),
        "usb4": collect_usb4(),
        "rdma": collect_rdma(),
        "sys": collect_sys(),
        "llm": collect_llm_and_logs(want_k),
    }
    print(json.dumps(out))
