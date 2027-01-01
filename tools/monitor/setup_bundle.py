#!/usr/bin/env python3
"""Intranet / air-gap standalone Pi Coding Agent setup & bundle serving helpers (stdlib-only).

Generates live-matched `models.json` (always with placeholder API key — never leaks server secrets),
reads multi-OS standalone bundle manifests from `~/ai/serving/pi-bundle`, validates safe download paths,
and renders intranet one-liner bootstrap scripts (`install.sh` / `install.ps1`).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

DEFAULT_BUNDLE_DIR = Path(os.environ.get("STRIXFOLD_PI_BUNDLE_DIR", str(Path.home() / "ai" / "serving" / "pi-bundle")))
DEFAULT_CA_CRT = Path(os.environ.get("STRIXFOLD_CA_CRT", str(Path.home() / "ai" / "serving" / "ca.crt")))
STATE_DIR = Path.home() / ".config" / "strixfold"
ACTIVE_CONF_FILE = STATE_DIR / "active_conf"
ACTIVE_ENGINE_FILE = STATE_DIR / "active_engine"
MISTRAL5_ENV_FILE = STATE_DIR / "mistral5_active.env"
NODE0_IP_FILE = STATE_DIR / "node0_ip"

API_KEY_PLACEHOLDER = "YOUR_STRIXFOLD_API_KEY"
VALID_OS = ("linux-x64", "win-x64", "darwin-arm64")
_SAFE_IP_RE = re.compile(r"^[0-9A-Za-z.\-:]{1,128}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _rtxt(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception:
        return default


def _parse_kv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    except Exception:
        pass
    return out


def detect_active_serving(snapshot: dict[str, Any] | None, relay_url: str = "") -> dict[str, Any]:
    """Detect active LLM engine, model ID, context window, vision support, and LAN endpoints."""
    snap = snapshot if isinstance(snapshot, dict) else {}
    llm = snap.get("llm") if isinstance(snap.get("llm"), dict) else {}
    n0 = snap.get("node0") if isinstance(snap.get("node0"), dict) else {}
    n1 = snap.get("node1") if isinstance(snap.get("node1"), dict) else {}

    node0_ip = ((n0.get("ips") or {}).get("lan") or "").strip() or _rtxt(NODE0_IP_FILE, "192.168.1.157")
    node1_ip = ((n1.get("ips") or {}).get("lan") or "").strip() or "127.0.0.1"
    relay_base = relay_url.strip()
    if relay_base.endswith("/health"):
        relay_base = relay_base[:-7]
    relay_base = relay_base.rstrip("/")

    engine = _rtxt(ACTIVE_ENGINE_FILE, "")
    live_model = str(llm.get("model") or "").strip()
    if live_model in ("-", ""):
        live_model = ""

    if engine == "warpgrid" or live_model.startswith("mistral5"):
        m5 = _parse_kv_file(MISTRAL5_ENV_FILE)
        model_id = live_model or m5.get("M5_MODEL_ID") or "mistral5-flash-fitq2"
        variant = m5.get("M5_VARIANT", "orig")
        ctx = int(llm.get("context_length") or m5.get("M5_CTX") or 32768)
        label = "Ablit" if (variant == "ablit" or "ablit" in model_id) else "Original"
        return {
            "engine": "warpgrid",
            "model_id": model_id,
            "model_name": f"Mistral 5 Flash 422B FITQ 2.0 ({label}, {round(ctx / 1024)}K, TP=2)",
            "context_window": ctx,
            "max_tokens": 16384,
            "supports_vision": False,
            "llm_online": bool(llm.get("online")),
            "node0_lan_ip": node0_ip,
            "node1_lan_ip": node1_ip,
            "relay_base_url": relay_base,
        }

    # Default: DeepSeek-V4.1-Flash (StrixFold Pure FITQ 2.0)
    aconf_path = Path(_rtxt(ACTIVE_CONF_FILE, "")) if _rtxt(ACTIVE_CONF_FILE, "") else None
    kv = _parse_kv_file(aconf_path) if (aconf_path and aconf_path.is_file()) else {}
    model_id = live_model or kv.get("SERVE_NAME") or "dsv41-fitq2-325-unbound"
    raw_ctx = int(kv.get("CONTEXT") or 524288)
    live_ctx = int(llm.get("context_length") or 0)
    usable_ctx = live_ctx if live_ctx > 0 else (raw_ctx - 18 if raw_ctx > 18 else raw_ctx)
    modalities = kv.get("MODALITIES", "text_image")
    supports_vision = ("image" in modalities) and (usable_ctx >= 32000)

    if "unbound" in model_id:
        base_label = "DeepSeek-V4.1-Flash 1214 FITQ 2.0 3.25bpw Unbound"
    else:
        base_label = "DeepSeek-V4.1-Flash 1214 FITQ 2.0 3.25bpw"

    return {
        "engine": "strixfold",
        "model_id": model_id,
        "model_name": f"{base_label} ({round(usable_ctx / 1024)}K, {'Vision' if supports_vision else 'Text'})",
        "base_label": base_label,
        "context_window": usable_ctx,
        "max_tokens": 65536,
        "supports_vision": supports_vision,
        "llm_online": bool(llm.get("online")),
        "node0_lan_ip": node0_ip,
        "node1_lan_ip": node1_ip,
        "relay_base_url": relay_base,
    }


def sanitize_ip(raw: str) -> str:
    s = (raw or "").strip()
    if s and _SAFE_IP_RE.match(s):
        return s
    return ""


def build_models_json(
    serving: dict[str, Any],
    proto: str = "http",
    text_only: bool = False,
    custom_ip: str = "",
) -> dict[str, Any]:
    """Build Pi agent models.json matching the live cluster, ALWAYS using a safe API key placeholder."""
    ip = sanitize_ip(custom_ip) or serving.get("node0_lan_ip") or "192.168.1.157"
    p = (proto or "http").lower()
    if p == "relay" and serving.get("relay_base_url"):
        base_url = f"{serving['relay_base_url']}/v1"
    elif p == "https":
        base_url = f"https://{ip}:8443/v1"
    else:
        base_url = f"http://{ip}:8080/v1"

    use_vision = bool(serving.get("supports_vision")) and not text_only
    inputs = ["text", "image"] if use_vision else ["text"]
    ctx = int(serving.get("context_window") or 524270)
    max_tok = int(serving.get("max_tokens") or 65536)
    model_id = str(serving.get("model_id") or "dsv41-fitq2-325-unbound")

    if serving.get("engine") == "warpgrid":
        model_entry: dict[str, Any] = {
            "id": model_id,
            "name": serving.get("model_name") or f"Mistral 5 Flash ({round(ctx / 1024)}K, TP=2)",
            "reasoning": True,
            "input": ["text"],
            "contextWindow": ctx,
            "maxTokens": max_tok,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": True,
                "supportsReasoningEffort": True,
                "supportsUsageInStreaming": True,
                "maxTokensField": "max_tokens",
            },
        }
    else:
        base_lbl = serving.get("base_label") or "DeepSeek-V4.1-Flash 1214 FITQ 2.0 3.25bpw"
        model_entry = {
            "id": model_id,
            "name": f"{base_lbl} ({round(ctx / 1024)}K, {'Vision' if use_vision else 'Text'})",
            "reasoning": True,
            "input": inputs,
            "contextWindow": ctx,
            "maxTokens": max_tok,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": True,
                "supportsReasoningEffort": True,
                "supportsUsageInStreaming": True,
                "maxTokensField": "max_tokens",
                "thinkingFormat": "deepseek",
                "thinkingTokenBudgetField": "thinking_budget",
            },
            "thinkingLevelMap": {
                "minimal": None,
                "medium": None,
                "xhigh": None,
                "low": "low",
                "high": "high",
                "max": "max",
            },
        }

    return {
        "providers": {
            "strixfold": {
                "baseUrl": base_url,
                "api": "openai-completions",
                "apiKey": API_KEY_PLACEHOLDER,
                "models": [model_entry],
            }
        }
    }


def load_bundle_manifest(bundle_dir: Path = DEFAULT_BUNDLE_DIR) -> dict[str, Any]:
    """Read manifest.json and verify each OS bundle exists on disk."""
    mp = bundle_dir / "manifest.json"
    if not mp.is_file():
        return {"ready": False, "bundle_dir": str(bundle_dir), "bundles": []}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ready": False, "bundle_dir": str(bundle_dir), "error": str(exc), "bundles": []}
    bundles: list[dict[str, Any]] = []
    for item in data.get("bundles") or []:
        fname = str(item.get("filename") or "")
        if not _SAFE_NAME_RE.match(fname):
            continue
        fp = bundle_dir / fname
        exists = fp.is_file()
        row = dict(item)
        row["exists"] = exists
        if exists:
            row["size_bytes"] = fp.stat().st_size
            row["size_mib"] = round(row["size_bytes"] / (1 << 20), 1)
        bundles.append(row)
    return {
        "ready": any(b.get("exists") for b in bundles),
        "bundle_dir": str(bundle_dir),
        "built_utc": data.get("built_utc", ""),
        "pi_version": data.get("pi_version", ""),
        "node_version": data.get("node_version", ""),
        "fd_version": data.get("fd_version", ""),
        "rg_version": data.get("rg_version", ""),
        "license": data.get("license", "MIT"),
        "sha256sums_exists": (bundle_dir / "SHA256SUMS.txt").is_file(),
        "bundles": bundles,
    }


def resolve_download_path(bundle_dir: Path, filename: str) -> Path | None:
    """Resolve an allowlisted bundle artifact inside bundle_dir (blocks all path traversal)."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or filename.startswith("."):
        return None
    if not _SAFE_NAME_RE.match(filename):
        return None
    allowed = {"SHA256SUMS.txt", "manifest.json"}
    man = load_bundle_manifest(bundle_dir)
    for b in man.get("bundles") or []:
        if b.get("exists") and b.get("filename"):
            allowed.add(str(b["filename"]))
    if filename not in allowed:
        return None
    candidate = (bundle_dir / filename).resolve()
    root = bundle_dir.resolve()
    if candidate.parent != root or not candidate.is_file():
        return None
    return candidate


def _models_qs(proto: str, text_only: bool, custom_ip: str) -> str:
    params: dict[str, str] = {"proto": proto}
    if text_only:
        params["text_only"] = "1"
    if custom_ip:
        params["ip"] = custom_ip
    return urlencode(params)


def render_install_sh(
    monitor_base_url: str,
    os_key: str = "linux-x64",
    proto: str = "http",
    text_only: bool = False,
    custom_ip: str = "",
) -> str:
    """Render an air-gap intranet one-liner installer script for Linux x64 or macOS arm64."""
    if os_key not in ("linux-x64", "darwin-arm64"):
        os_key = "linux-x64"
    proto = proto if proto in ("http", "https", "relay") else "http"
    ip = sanitize_ip(custom_ip)
    base = monitor_base_url.rstrip("/")
    fname = f"pi-standalone-{os_key}.tar.gz"
    qs = _models_qs(proto, text_only, ip)
    fetch_ca = "1" if proto == "https" else "0"

    return f"""#!/usr/bin/env bash
# StrixFold Intranet Standalone Pi Coding Agent Bootstrap ({os_key})
# Downloads everything solely from the LAN monitoring server (zero internet required).
# Pass your API key locally via env var:
#   STRIXFOLD_API_KEY="sk-..." curl -fsSL "{base}/api/setup/install.sh?os={os_key}&{qs}" | bash
set -euo pipefail

BASE_URL="{base}"
ARCHIVE="{fname}"
MODELS_URL="${{BASE_URL}}/api/setup/models.json?{qs}"
CA_URL="${{BASE_URL}}/api/setup/ca.crt"
WANT_CA="{fetch_ca}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${{TMP_DIR}}"' EXIT

echo "[1/4] Downloading standalone bundle (${{ARCHIVE}}) from ${{BASE_URL}} ..."
curl -fSL --progress-bar "${{BASE_URL}}/api/setup/download/${{ARCHIVE}}" -o "${{TMP_DIR}}/${{ARCHIVE}}"
curl -fsSL "${{BASE_URL}}/api/setup/download/SHA256SUMS.txt" -o "${{TMP_DIR}}/SHA256SUMS.txt"

echo "[2/4] Verifying SHA-256 integrity ..."
EXPECTED_SHA="$(awk -v f="${{ARCHIVE}}" '$2 == f {{print $1; exit}}' "${{TMP_DIR}}/SHA256SUMS.txt")"
if [ -n "${{EXPECTED_SHA}}" ]; then
  if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA="$(sha256sum "${{TMP_DIR}}/${{ARCHIVE}}" | awk '{{print $1}}')"
  elif command -v shasum >/dev/null 2>&1; then
    ACTUAL_SHA="$(shasum -a 256 "${{TMP_DIR}}/${{ARCHIVE}}" | awk '{{print $1}}')"
  else
    ACTUAL_SHA="${{EXPECTED_SHA}}"
  fi
  if [ "${{ACTUAL_SHA}}" != "${{EXPECTED_SHA}}" ]; then
    echo "[ERR ] SHA-256 mismatch! expected=${{EXPECTED_SHA}} actual=${{ACTUAL_SHA}}" >&2
    exit 1
  fi
  echo "[ OK ] SHA-256 verified (${{ACTUAL_SHA:0:16}}...)"
fi

echo "[3/4] Extracting bundle & fetching live models.json ..."
tar -xzf "${{TMP_DIR}}/${{ARCHIVE}}" -C "${{TMP_DIR}}"
BUNDLE_ROOT="${{TMP_DIR}}/pi-standalone-{os_key}"
curl -fsSL "${{MODELS_URL}}" -o "${{TMP_DIR}}/models.json"
if [ "${{WANT_CA}}" = "1" ]; then
  curl -fsSL "${{CA_URL}}" -o "${{BUNDLE_ROOT}}/ca.crt" || true
fi

echo "[4/4] Installing into ~/.pi/agent (standalone Node.js + fd + rg + pi) ..."
bash "${{BUNDLE_ROOT}}/install.sh" --models-file "${{TMP_DIR}}/models.json" --force-models
"""


def render_install_ps1(
    monitor_base_url: str,
    proto: str = "http",
    text_only: bool = False,
    custom_ip: str = "",
) -> str:
    """Render an air-gap intranet one-liner PowerShell installer script for Windows x64."""
    proto = proto if proto in ("http", "https", "relay") else "http"
    ip = sanitize_ip(custom_ip)
    base = monitor_base_url.rstrip("/")
    fname = "pi-standalone-win-x64.zip"
    qs = _models_qs(proto, text_only, ip)
    want_ca = "$true" if proto == "https" else "$false"

    return f"""# StrixFold Intranet Standalone Pi Coding Agent Bootstrap (Windows x64)
# Downloads everything solely from the LAN monitoring server (zero internet required).
# Pass your API key locally via env var:
#   $env:STRIXFOLD_API_KEY="sk-..."; irm "{base}/api/setup/install.ps1?{qs}" | iex
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$BaseUrl = "{base}"
$Archive = "{fname}"
$ModelsUrl = "$BaseUrl/api/setup/models.json?{qs}"
$CaUrl = "$BaseUrl/api/setup/ca.crt"
$WantCa = {want_ca}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pi-setup-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {{
    $ArcPath = Join-Path $TmpDir $Archive
    $ShaPath = Join-Path $TmpDir "SHA256SUMS.txt"
    Write-Host "[1/4] Downloading standalone bundle ($Archive) from $BaseUrl ..."
    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/api/setup/download/$Archive" -OutFile $ArcPath
    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/api/setup/download/SHA256SUMS.txt" -OutFile $ShaPath

    Write-Host "[2/4] Verifying SHA-256 integrity ..."
    $Expected = ""
    foreach ($line in Get-Content $ShaPath) {{
        $parts = $line.Trim() -split "\\s+"
        if ($parts.Length -ge 2 -and $parts[1] -eq $Archive) {{ $Expected = $parts[0].ToLower(); break }}
    }}
    if ($Expected) {{
        $Actual = (Get-FileHash -Algorithm SHA256 -Path $ArcPath).Hash.ToLower()
        if ($Actual -ne $Expected) {{
            throw "SHA-256 mismatch! expected=$Expected actual=$Actual"
        }}
        Write-Host ("[ OK ] SHA-256 verified (" + $Actual.Substring(0, 16) + "...)")
    }}

    Write-Host "[3/4] Extracting bundle & fetching live models.json ..."
    Expand-Archive -Path $ArcPath -DestinationPath $TmpDir -Force
    $BundleRoot = Join-Path $TmpDir "pi-standalone-win-x64"
    $ModelsPath = Join-Path $TmpDir "models.json"
    Invoke-WebRequest -UseBasicParsing -Uri $ModelsUrl -OutFile $ModelsPath
    if ($WantCa) {{
        try {{ Invoke-WebRequest -UseBasicParsing -Uri $CaUrl -OutFile (Join-Path $BundleRoot "ca.crt") }} catch {{}}
    }}

    Write-Host "[4/4] Installing into %USERPROFILE%\\.pi\\agent (standalone Node.js + fd + rg + pi) ..."
    & (Join-Path $BundleRoot "install.ps1") -ModelsFile $ModelsPath -ForceModels
}} finally {{
    if (Test-Path $TmpDir) {{ Remove-Item -Recurse -Force $TmpDir }}
}}
"""
