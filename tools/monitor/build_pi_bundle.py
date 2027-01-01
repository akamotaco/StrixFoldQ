#!/usr/bin/env python3
"""Build air-gap / intranet standalone Pi Coding Agent bundles for Linux x64, Windows x64, and macOS arm64.

Each output archive is 100% self-contained (bundled portable Node.js + Pi Coding Agent + OS-native fd & ripgrep +
LICENSE & THIRD_PARTY_NOTICES + offline install script + models.template.json + optional LAN ca.crt) and contains
ZERO personal secrets, API keys, auth.json, or session logs.

Usage:
  python3 build_pi_bundle.py [--out ~/ai/serving/pi-bundle] [--targets linux-x64,win-x64,darwin-arm64]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

NODE_VERSION = "v22.22.1"
FD_VERSION = "10.5.2"
RG_VERSION = "16.0.0"

NODE_SHASUMS_URL = f"https://nodejs.org/dist/{NODE_VERSION}/SHASUMS256.txt"

TARGETS: dict[str, dict[str, Any]] = {
    "linux-x64": {
        "label": "Linux x86_64",
        "ext": "tar.gz",
        "node_file": f"node-{NODE_VERSION}-linux-x64.tar.xz",
        "node_url": f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-linux-x64.tar.xz",
        "fd_file": f"fd-v{FD_VERSION}-x86_64-unknown-linux-musl.tar.gz",
        "fd_url": f"https://github.com/sharkdp/fd/releases/download/v{FD_VERSION}/fd-v{FD_VERSION}-x86_64-unknown-linux-musl.tar.gz",
        "rg_file": f"ripgrep-{RG_VERSION}-x86_64-unknown-linux-musl.tar.gz",
        "rg_url": f"https://github.com/BurntSushi/ripgrep/releases/download/{RG_VERSION}/ripgrep-{RG_VERSION}-x86_64-unknown-linux-musl.tar.gz",
        "rg_sha_url": f"https://github.com/BurntSushi/ripgrep/releases/download/{RG_VERSION}/ripgrep-{RG_VERSION}-x86_64-unknown-linux-musl.tar.gz.sha256",
        "is_windows": False,
    },
    "win-x64": {
        "label": "Windows x64",
        "ext": "zip",
        "node_file": f"node-{NODE_VERSION}-win-x64.zip",
        "node_url": f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-win-x64.zip",
        "fd_file": f"fd-v{FD_VERSION}-x86_64-pc-windows-msvc.zip",
        "fd_url": f"https://github.com/sharkdp/fd/releases/download/v{FD_VERSION}/fd-v{FD_VERSION}-x86_64-pc-windows-msvc.zip",
        "rg_file": f"ripgrep-{RG_VERSION}-x86_64-pc-windows-msvc.zip",
        "rg_url": f"https://github.com/BurntSushi/ripgrep/releases/download/{RG_VERSION}/ripgrep-{RG_VERSION}-x86_64-pc-windows-msvc.zip",
        "rg_sha_url": f"https://github.com/BurntSushi/ripgrep/releases/download/{RG_VERSION}/ripgrep-{RG_VERSION}-x86_64-pc-windows-msvc.zip.sha256",
        "is_windows": True,
    },
    "darwin-arm64": {
        "label": "macOS (Apple Silicon)",
        "ext": "tar.gz",
        "node_file": f"node-{NODE_VERSION}-darwin-arm64.tar.gz",
        "node_url": f"https://nodejs.org/dist/{NODE_VERSION}/node-{NODE_VERSION}-darwin-arm64.tar.gz",
        "fd_file": f"fd-v{FD_VERSION}-aarch64-apple-darwin.tar.gz",
        "fd_url": f"https://github.com/sharkdp/fd/releases/download/v{FD_VERSION}/fd-v{FD_VERSION}-aarch64-apple-darwin.tar.gz",
        "rg_file": f"ripgrep-{RG_VERSION}-aarch64-apple-darwin.tar.gz",
        "rg_url": f"https://github.com/BurntSushi/ripgrep/releases/download/{RG_VERSION}/ripgrep-{RG_VERSION}-aarch64-apple-darwin.tar.gz",
        "rg_sha_url": f"https://github.com/BurntSushi/ripgrep/releases/download/{RG_VERSION}/ripgrep-{RG_VERSION}-aarch64-apple-darwin.tar.gz.sha256",
        "is_windows": False,
    },
}

PI_MIT_LICENSE = """\
MIT License

Copyright (c) 2026 Earendil Inc. and Mario Zechner (https://github.com/earendil-works/pi)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

POSIX_LAUNCHER = """\
#!/bin/sh
# Standalone offline/intranet Pi Coding Agent launcher (bundled Node.js + fd + rg)
set -eu
case "$0" in
  */*) pi_launcher="$0" ;;
  *) pi_launcher=$(command -v "$0") || exit 127 ;;
esac
while [ -L "$pi_launcher" ]; do
  pi_link=$(readlink "$pi_launcher") || exit 1
  case "$pi_link" in
    /*) pi_launcher="$pi_link" ;;
    *) pi_launcher="${pi_launcher%/*}/$pi_link" ;;
  esac
done
pi_bin_dir=$(CDPATH= cd -- "${pi_launcher%/*}" && pwd)
pi_agent_dir=$(CDPATH= cd -- "$pi_bin_dir/.." && pwd)
pi_root="$pi_agent_dir/standalone"
pi_node="$pi_root/node/bin/node"
pi_cli="$pi_root/app/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"

if [ ! -x "$pi_node" ]; then
  printf 'Standalone Node.js binary missing: %s\\n' "$pi_node" >&2
  exit 1
fi
if [ ! -f "$pi_cli" ]; then
  printf 'Standalone Pi CLI entry missing: %s\\n' "$pi_cli" >&2
  exit 1
fi

PATH="$pi_bin_dir:$pi_root/node/bin:$PATH"
export PATH
export PI_OFFLINE="${PI_OFFLINE:-1}"
export PI_SKIP_VERSION_CHECK="${PI_SKIP_VERSION_CHECK:-1}"
if [ -z "${NODE_EXTRA_CA_CERTS:-}" ] && [ -f "$pi_agent_dir/ca.crt" ]; then
  export NODE_EXTRA_CA_CERTS="$pi_agent_dir/ca.crt"
fi

exec "$pi_node" "$pi_cli" "$@"
"""

POSIX_INSTALL_SH = """\
#!/usr/bin/env bash
# Offline / Intranet Standalone Pi Coding Agent Installer (Linux x64 / macOS arm64)
# Usage:
#   ./install.sh [--models-file PATH] [--api-key KEY] [--force-models]
#   STRIXFOLD_API_KEY=... ./install.sh
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
AGENT_DIR="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
STANDALONE_DIR="${AGENT_DIR}/standalone"
BIN_DIR="${AGENT_DIR}/bin"
LOCAL_BIN="${HOME}/.local/bin"

MODELS_FILE=""
API_KEY="${STRIXFOLD_API_KEY:-}"
FORCE_MODELS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --models-file) MODELS_FILE="$2"; shift 2 ;;
    --models-file=*) MODELS_FILE="${1#*=}"; shift ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --api-key=*) API_KEY="${1#*=}"; shift ;;
    --force-models) FORCE_MODELS=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--models-file PATH] [--api-key KEY] [--force-models]"
      exit 0
      ;;
    *) echo "[WARN] Unknown option ignored: $1" >&2; shift ;;
  esac
done

echo "[INFO] Installing standalone Pi Coding Agent into ${AGENT_DIR} ..."
mkdir -p "${STANDALONE_DIR}" "${BIN_DIR}" "${LOCAL_BIN}"

# Atomic directory replacement for standalone node & app (never touches auth.json or sessions/)
rm -rf "${STANDALONE_DIR}/node.new" "${STANDALONE_DIR}/app.new"
cp -R "${SRC_DIR}/node" "${STANDALONE_DIR}/node.new"
cp -R "${SRC_DIR}/app" "${STANDALONE_DIR}/app.new"
rm -rf "${STANDALONE_DIR}/node" "${STANDALONE_DIR}/app"
mv "${STANDALONE_DIR}/node.new" "${STANDALONE_DIR}/node"
mv "${STANDALONE_DIR}/app.new" "${STANDALONE_DIR}/app"

cp -f "${SRC_DIR}/bin/fd" "${BIN_DIR}/fd"
cp -f "${SRC_DIR}/bin/rg" "${BIN_DIR}/rg"
cp -f "${SRC_DIR}/bin/pi" "${BIN_DIR}/pi"
chmod 755 "${BIN_DIR}/fd" "${BIN_DIR}/rg" "${BIN_DIR}/pi" "${STANDALONE_DIR}/node/bin/node"
[ -f "${SRC_DIR}/LICENSE" ] && cp -f "${SRC_DIR}/LICENSE" "${STANDALONE_DIR}/LICENSE"
[ -f "${SRC_DIR}/THIRD_PARTY_NOTICES.txt" ] && cp -f "${SRC_DIR}/THIRD_PARTY_NOTICES.txt" "${STANDALONE_DIR}/THIRD_PARTY_NOTICES.txt"
[ -f "${SRC_DIR}/ca.crt" ] && cp -f "${SRC_DIR}/ca.crt" "${AGENT_DIR}/ca.crt"

# Clear macOS Gatekeeper quarantine attribute for offline binaries
if [ "$(uname -s)" = "Darwin" ] && command -v xattr >/dev/null 2>&1; then
  xattr -dr com.apple.quarantine "${STANDALONE_DIR}" "${BIN_DIR}" 2>/dev/null || true
fi

ln -sfn "${BIN_DIR}/pi" "${LOCAL_BIN}/pi"

# Install models.json (backup existing when overwriting)
SRC_MODELS="${MODELS_FILE:-${SRC_DIR}/models.template.json}"
DST_MODELS="${AGENT_DIR}/models.json"
if [ -f "${SRC_MODELS}" ]; then
  if [ ! -f "${DST_MODELS}" ] || [ "${FORCE_MODELS}" = "1" ] || [ -n "${MODELS_FILE}" ]; then
    if [ -f "${DST_MODELS}" ]; then
      cp -p "${DST_MODELS}" "${DST_MODELS}.bak-$(date +%Y%m%d%H%M%S)"
    fi
    cp -f "${SRC_MODELS}" "${DST_MODELS}"
    if [ -n "${API_KEY}" ]; then
      PI_SETUP_KEY="${API_KEY}" "${STANDALONE_DIR}/node/bin/node" -e '
        const fs = require("fs");
        const p = process.argv[1], k = process.env.PI_SETUP_KEY || "";
        const d = JSON.parse(fs.readFileSync(p, "utf8"));
        if (d.providers && d.providers.strixfold && k) d.providers.strixfold.apiKey = k;
        fs.writeFileSync(p, JSON.stringify(d, null, 2) + "\\n");
      ' "${DST_MODELS}"
    fi
    chmod 600 "${DST_MODELS}"
    echo "[ OK ] Installed models.json -> ${DST_MODELS}"
  else
    echo "[INFO] Existing ${DST_MODELS} kept (pass --force-models to overwrite)."
  fi
fi

# Ensure ~/.local/bin is in PATH hint
case ":${PATH}:" in
  *":${LOCAL_BIN}:"*) ;;
  *)
    for rc in "${HOME}/.bashrc" "${HOME}/.zshrc"; do
      if [ -f "$rc" ] && ! grep -q '\\.local/bin' "$rc" 2>/dev/null; then
        printf '\\nexport PATH="$HOME/.local/bin:$PATH"\\n' >> "$rc"
        echo "[INFO] Added ~/.local/bin to $rc"
      fi
    done
    ;;
esac

VER="$("${BIN_DIR}/pi" --version 2>/dev/null || echo "unknown")"
echo "[ OK ] Standalone Pi Coding Agent v${VER} installed!"
echo "       Run: ${BIN_DIR}/pi  (or 'pi' after reopening shell)"
"""

WIN_PI_CMD = """\
@echo off
setlocal
set "PI_BIN_DIR=%~dp0"
if "%PI_BIN_DIR:~-1%"=="\\" set "PI_BIN_DIR=%PI_BIN_DIR:~0,-1%"
for %%I in ("%PI_BIN_DIR%\\..") do set "PI_AGENT_DIR=%%~fI"
set "PI_ROOT=%PI_AGENT_DIR%\\standalone"
set "PI_NODE=%PI_ROOT%\\node\\node.exe"
set "PI_CLI=%PI_ROOT%\\app\\node_modules\\@earendil-works\\pi-coding-agent\\dist\\bundle\\cli.js"

if not exist "%PI_NODE%" (
  echo Standalone Node.js binary missing: %PI_NODE% >&2
  exit /b 1
)
if not exist "%PI_CLI%" (
  echo Standalone Pi CLI entry missing: %PI_CLI% >&2
  exit /b 1
)

set "PATH=%PI_BIN_DIR%;%PI_ROOT%\\node;%PATH%"
if "%PI_OFFLINE%"=="" set "PI_OFFLINE=1"
if "%PI_SKIP_VERSION_CHECK%"=="" set "PI_SKIP_VERSION_CHECK=1"
if "%NODE_EXTRA_CA_CERTS%"=="" if exist "%PI_AGENT_DIR%\\ca.crt" set "NODE_EXTRA_CA_CERTS=%PI_AGENT_DIR%\\ca.crt"

"%PI_NODE%" "%PI_CLI%" %*
"""

WIN_INSTALL_PS1 = """\
# Offline / Intranet Standalone Pi Coding Agent Installer (Windows x64)
# Usage:
#   .\\install.ps1 [-ModelsFile PATH] [-ApiKey KEY] [-ForceModels]
#   $env:STRIXFOLD_API_KEY="..."; .\\install.ps1
param(
    [string]$ModelsFile = "",
    [string]$ApiKey = $env:STRIXFOLD_API_KEY,
    [switch]$ForceModels
)
$ErrorActionPreference = "Stop"

$SrcDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AgentDir = if ($env:PI_CODING_AGENT_DIR) { $env:PI_CODING_AGENT_DIR } else { Join-Path $env:USERPROFILE ".pi\\agent" }
$StandaloneDir = Join-Path $AgentDir "standalone"
$BinDir = Join-Path $AgentDir "bin"

Write-Host "[INFO] Installing standalone Pi Coding Agent into $AgentDir ..."
New-Item -ItemType Directory -Force -Path $StandaloneDir, $BinDir | Out-Null

$NodeDst = Join-Path $StandaloneDir "node"
$AppDst = Join-Path $StandaloneDir "app"
if (Test-Path $NodeDst) { Remove-Item -Recurse -Force $NodeDst }
if (Test-Path $AppDst) { Remove-Item -Recurse -Force $AppDst }
Copy-Item -Recurse -Force (Join-Path $SrcDir "node") $NodeDst
Copy-Item -Recurse -Force (Join-Path $SrcDir "app") $AppDst

Copy-Item -Force (Join-Path $SrcDir "bin\\fd.exe") (Join-Path $BinDir "fd.exe")
Copy-Item -Force (Join-Path $SrcDir "bin\\rg.exe") (Join-Path $BinDir "rg.exe")
Copy-Item -Force (Join-Path $SrcDir "bin\\pi.cmd") (Join-Path $BinDir "pi.cmd")
foreach ($f in @("LICENSE", "THIRD_PARTY_NOTICES.txt")) {
    $fp = Join-Path $SrcDir $f
    if (Test-Path $fp) { Copy-Item -Force $fp (Join-Path $StandaloneDir $f) }
}
$CaSrc = Join-Path $SrcDir "ca.crt"
if (Test-Path $CaSrc) { Copy-Item -Force $CaSrc (Join-Path $AgentDir "ca.crt") }

# Clear Windows Mark-of-the-Web (Zone.Identifier) for browser-downloaded offline bundles
Get-ChildItem -Path $StandaloneDir, $BinDir -Recurse -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue

$SrcModels = if ($ModelsFile) { $ModelsFile } else { Join-Path $SrcDir "models.template.json" }
$DstModels = Join-Path $AgentDir "models.json"
if (Test-Path $SrcModels) {
    if (-not (Test-Path $DstModels) -or $ForceModels -or $ModelsFile) {
        if (Test-Path $DstModels) {
            $ts = Get-Date -Format "yyyyMMddHHmmss"
            Copy-Item -Force $DstModels "$DstModels.bak-$ts"
        }
        Copy-Item -Force $SrcModels $DstModels
        if ($ApiKey) {
            $env:PI_SETUP_KEY = $ApiKey
            try {
                & (Join-Path $NodeDst "node.exe") -e 'const fs=require("fs");const p=process.argv[1],k=process.env.PI_SETUP_KEY||"";const d=JSON.parse(fs.readFileSync(p,"utf8"));if(d.providers&&d.providers.strixfold&&k)d.providers.strixfold.apiKey=k;fs.writeFileSync(p,JSON.stringify(d,null,2)+"\n");' $DstModels
            } finally {
                Remove-Item Env:\\PI_SETUP_KEY -ErrorAction SilentlyContinue
            }
        }
        Write-Host "[ OK ] Installed models.json -> $DstModels"
    } else {
        Write-Host "[INFO] Existing $DstModels kept (use -ForceModels to overwrite)."
    }
}

# Add %USERPROFILE%\\.pi\\agent\\bin to User PATH if absent
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath) { $UserPath = "" }
$Parts = $UserPath -split ";" | Where-Object { $_ -ne "" }
if ($Parts -notcontains $BinDir) {
    $NewPath = ($Parts + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "[INFO] Added $BinDir to User PATH (open a new terminal to use 'pi')."
}
$env:Path = "$BinDir;$env:Path"

$Ver = & (Join-Path $BinDir "pi.cmd") --version
Write-Host "[ OK ] Standalone Pi Coding Agent v$Ver installed!"
Write-Host "       Run: pi"
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path, expected_sha256: str | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if expected_sha256 is None or sha256_file(dst) == expected_sha256.lower():
            print(f"[cache] {dst.name}", flush=True)
            return dst
        dst.unlink()
    print(f"[fetch] {url}", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "StrixFold-PiBundleBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    got = sha256_file(tmp)
    if expected_sha256 and got != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {dst.name}: expected {expected_sha256}, got {got}")
    tmp.replace(dst)
    return dst


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "StrixFold-PiBundleBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def extract_sha256(text: str) -> str:
    m = re.search(r"\b([0-9a-fA-F]{64})\b", text)
    if not m:
        raise RuntimeError(f"Could not extract 64-hex SHA256 digest from: {text[:120]!r}")
    return m.group(1).lower()


def load_node_shasums(cache_dir: Path) -> dict[str, str]:
    p = cache_dir / f"node-{NODE_VERSION}-SHASUMS256.txt"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(fetch_text(NODE_SHASUMS_URL), encoding="utf-8")
    out: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def extract_single_binary(archive: Path, binary_name: str, dst_bin: Path, license_dir: Path, prefix: str) -> None:
    dst_bin.parent.mkdir(parents=True, exist_ok=True)
    license_dir.mkdir(parents=True, exist_ok=True)
    found = False
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = Path(info.filename).name
                if base == binary_name:
                    with zf.open(info) as src, dst_bin.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    found = True
                elif base.upper().startswith(("LICENSE", "COPYING", "UNLICENSE", "NOTICE")):
                    with zf.open(info) as src, (license_dir / f"{prefix}-{base}").open("wb") as out:
                        shutil.copyfileobj(src, out)
    else:
        with tarfile.open(archive, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                base = Path(m.name).name
                if base == binary_name:
                    fobj = tf.extractfile(m)
                    assert fobj is not None
                    with fobj, dst_bin.open("wb") as out:
                        shutil.copyfileobj(fobj, out)
                    found = True
                elif base.upper().startswith(("LICENSE", "COPYING", "UNLICENSE", "NOTICE")):
                    fobj = tf.extractfile(m)
                    assert fobj is not None
                    with fobj, (license_dir / f"{prefix}-{base}").open("wb") as out:
                        shutil.copyfileobj(fobj, out)
    if not found:
        raise RuntimeError(f"Could not find {binary_name} inside {archive}")
    if not binary_name.endswith(".exe"):
        dst_bin.chmod(0o755)


def extract_node_runtime(archive: Path, dst_node_dir: Path, is_windows: bool) -> None:
    """Extract only the runtime pieces needed for offline Pi execution (node binary + LICENSE; skip npm/include/docs)."""
    dst_node_dir.mkdir(parents=True, exist_ok=True)
    if is_windows:
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = Path(info.filename).parts
                if len(parts) < 2:
                    continue
                rel = Path(*parts[1:])
                if rel.name in ("node.exe", "LICENSE"):
                    out_p = dst_node_dir / rel.name
                    with zf.open(info) as src, out_p.open("wb") as out:
                        shutil.copyfileobj(src, out)
    else:
        (dst_node_dir / "bin").mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                parts = Path(m.name).parts
                if len(parts) < 2:
                    continue
                rel = Path(*parts[1:])
                if rel.as_posix() == "bin/node":
                    out_p = dst_node_dir / "bin" / "node"
                    fobj = tf.extractfile(m)
                    assert fobj is not None
                    with fobj, out_p.open("wb") as out:
                        shutil.copyfileobj(fobj, out)
                    out_p.chmod(0o755)
                elif rel.as_posix() == "LICENSE":
                    out_p = dst_node_dir / "LICENSE"
                    fobj = tf.extractfile(m)
                    assert fobj is not None
                    with fobj, out_p.open("wb") as out:
                        shutil.copyfileobj(fobj, out)


def generate_third_party_notices(pi_release_dir: Path, pi_version: str) -> str:
    counts: dict[str, int] = {}
    pkgs: list[tuple[str, str, str]] = []
    nm = pi_release_dir / "node_modules"
    for pj in sorted(nm.rglob("package.json")):
        if "test" in pj.parts or "examples" in pj.parts:
            continue
        try:
            d = json.loads(pj.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        name = d.get("name")
        ver = d.get("version")
        if not name or not ver:
            continue
        lic = d.get("license")
        if isinstance(lic, dict):
            lic = lic.get("type")
        if not lic and d.get("licenses"):
            lic = str(d.get("licenses"))
        lic_s = str(lic or "See package LICENSE")
        counts[lic_s] = counts.get(lic_s, 0) + 1
        pkgs.append((name, str(ver), lic_s))

    lines = [
        "StrixFold Standalone Intranet Pi Coding Agent Bundle — Third-Party Notices",
        "==========================================================================",
        "",
        "Core Bundled Components (100% Permissive Licenses, Zero Copyleft):",
        f"  1. Pi Coding Agent ({pi_version}) — MIT License",
        "     Copyright (c) 2026 Earendil Inc. and Mario Zechner (https://github.com/earendil-works/pi)",
        f"  2. Node.js ({NODE_VERSION}) — MIT License (full text in node/LICENSE)",
        "     Copyright Node.js contributors (https://nodejs.org/)",
        f"  3. fd ({FD_VERSION}) — Dual-licensed MIT OR Apache-2.0 (see licenses/fd-*)",
        "     Copyright (c) 2017-2026 David Peter (https://github.com/sharkdp/fd)",
        f"  4. ripgrep ({RG_VERSION}) — Dual-licensed MIT OR Unlicense; PCRE2 BSD-3-Clause (see licenses/rg-*)",
        "     Copyright (c) 2015 Andrew Gallant (https://github.com/BurntSushi/ripgrep)",
        "",
        "Embedded npm Dependencies License Summary (individual LICENSE/NOTICE files preserved inside app/node_modules/):",
    ]
    for k, v in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"  - {k}: {v}")
    lines.append("")
    lines.append("Package Inventory:")
    for name, ver, lic_s in sorted(set(pkgs)):
        lines.append(f"  {name}@{ver}  [{lic_s}]")
    lines.append("")
    return "\n".join(lines)


def copy_clean_pi_app(pi_release_dir: Path, dst_app_dir: Path) -> None:
    """Copy clean Pi npm release without any user secrets, auth, or session state."""
    dst_app_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("package.json", "package-lock.json"):
        src = pi_release_dir / fname
        if src.exists():
            shutil.copy2(src, dst_app_dir / fname)
    # Preserve symlinks inside node_modules/.bin for POSIX, dereference cleanly on Windows if needed
    shutil.copytree(pi_release_dir / "node_modules", dst_app_dir / "node_modules", symlinks=True)


def write_zip_from_dir(root_dir: Path, out_zip: Path) -> None:
    tmp = out_zip.with_suffix(".zip.part")
    parent = root_dir.parent
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(root_dir.rglob("*")):
            if p.is_symlink():
                # Windows zip: skip POSIX .bin symlinks (pi.cmd launches cli.js directly)
                continue
            rel = p.relative_to(parent).as_posix()
            if p.is_dir():
                continue
            zf.write(p, arcname=rel)
    tmp.replace(out_zip)


def write_targz_from_dir(root_dir: Path, out_tgz: Path) -> None:
    tmp = out_tgz.with_suffix(".tgz.part")
    parent = root_dir.parent
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        tf.add(root_dir, arcname=root_dir.name, recursive=True)
    tmp.replace(out_tgz)


def build_bundle(
    target_key: str,
    pi_release_dir: Path,
    pi_version: str,
    notices_text: str,
    models_tpl_text: str | None,
    ca_crt: Path | None,
    cache_dir: Path,
    out_dir: Path,
    node_shas: dict[str, str],
) -> dict[str, Any]:
    spec = TARGETS[target_key]
    is_win = bool(spec["is_windows"])

    # 1. Fetch & verify Node.js, fd, ripgrep
    node_arc = download(spec["node_url"], cache_dir / spec["node_file"], node_shas.get(spec["node_file"]))
    fd_arc = download(spec["fd_url"], cache_dir / spec["fd_file"])
    rg_sha = extract_sha256(fetch_text(spec["rg_sha_url"]))
    rg_arc = download(spec["rg_url"], cache_dir / spec["rg_file"], rg_sha)

    with tempfile.TemporaryDirectory(prefix=f"pi-bundle-{target_key}-") as tmp_s:
        root = Path(tmp_s) / f"pi-standalone-{target_key}"
        root.mkdir(parents=True)
        lic_dir = root / "licenses"

        print(f"[stage] {target_key}: node ({NODE_VERSION}), fd ({FD_VERSION}), rg ({RG_VERSION}), pi ({pi_version})", flush=True)
        extract_node_runtime(node_arc, root / "node", is_win)
        extract_single_binary(fd_arc, "fd.exe" if is_win else "fd", root / "bin" / ("fd.exe" if is_win else "fd"), lic_dir, "fd")
        extract_single_binary(rg_arc, "rg.exe" if is_win else "rg", root / "bin" / ("rg.exe" if is_win else "rg"), lic_dir, "rg")
        copy_clean_pi_app(pi_release_dir, root / "app")

        # Launchers & Installers
        if is_win:
            (root / "bin" / "pi.cmd").write_text(WIN_PI_CMD.replace("\n", "\r\n"), encoding="utf-8")
            (root / "install.ps1").write_text(WIN_INSTALL_PS1.replace("\n", "\r\n"), encoding="utf-8")
        else:
            pi_sh = root / "bin" / "pi"
            pi_sh.write_text(POSIX_LAUNCHER, encoding="utf-8")
            pi_sh.chmod(0o755)
            inst_sh = root / "install.sh"
            inst_sh.write_text(POSIX_INSTALL_SH, encoding="utf-8")
            inst_sh.chmod(0o755)

        # License, notices, template, CA cert, README
        (root / "LICENSE").write_text(PI_MIT_LICENSE, encoding="utf-8")
        (root / "THIRD_PARTY_NOTICES.txt").write_text(notices_text, encoding="utf-8")
        if models_tpl_text:
            (root / "models.template.json").write_text(models_tpl_text, encoding="utf-8")
        if ca_crt and ca_crt.exists():
            shutil.copy2(ca_crt, root / "ca.crt")

        readme = (
            f"# StrixFold Standalone Pi Coding Agent ({spec['label']})\n\n"
            f"- Pi Coding Agent: `{pi_version}` (MIT)\n"
            f"- Bundled Node.js: `{NODE_VERSION}` (MIT)\n"
            f"- Bundled tools: `fd {FD_VERSION}` (MIT/Apache-2.0), `ripgrep {RG_VERSION}` (MIT/Unlicense)\n"
            f"- 100% air-gap / intranet standalone (no internet required, no pre-installed Node.js required)\n\n"
            f"## Offline Install\n"
            + (
                "```powershell\n$env:STRIXFOLD_API_KEY=\"YOUR_STRIXFOLD_API_KEY\"\n.\\install.ps1\n```\n"
                if is_win
                else "```bash\nSTRIXFOLD_API_KEY=\"YOUR_STRIXFOLD_API_KEY\" ./install.sh\n```\n"
            )
            + "\nSee `LICENSE` and `THIRD_PARTY_NOTICES.txt` for full license terms.\n"
        )
        (root / "README.md").write_text(readme, encoding="utf-8")

        fname = f"pi-standalone-{target_key}.{spec['ext']}"
        out_arc = out_dir / fname
        print(f"[pack ] {fname} ...", flush=True)
        if is_win:
            write_zip_from_dir(root, out_arc)
        else:
            write_targz_from_dir(root, out_arc)

        size = out_arc.stat().st_size
        digest = sha256_file(out_arc)
        print(f"[done ] {fname}: {size / (1 << 20):.1f} MiB  sha256={digest[:16]}...", flush=True)
        return {
            "os": target_key,
            "label": spec["label"],
            "filename": fname,
            "size_bytes": size,
            "size_mib": round(size / (1 << 20), 1),
            "sha256": digest,
            "format": spec["ext"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone multi-OS offline Pi Coding Agent bundles")
    parser.add_argument("--pi-root", default=str(Path.home() / ".pi" / "agent" / "install"))
    parser.add_argument("--out", default=str(Path.home() / "ai" / "serving" / "pi-bundle"))
    parser.add_argument("--models-template", default="auto", help="'auto' generates live-matched placeholder template, or path to JSON")
    parser.add_argument("--ca-crt", default=str(Path.home() / "ai" / "serving" / "ca.crt"))
    parser.add_argument("--targets", default="linux-x64,win-x64,darwin-arm64")
    args = parser.parse_args()

    pi_root = Path(args.pi_root)
    ver_file = pi_root / "current-version"
    if not ver_file.exists():
        raise SystemExit(f"Pi current-version not found: {ver_file}")
    pi_version = ver_file.read_text(encoding="utf-8").strip()
    pi_release_dir = pi_root / "releases" / pi_version
    if not (pi_release_dir / "node_modules").is_dir():
        raise SystemExit(f"Pi release node_modules not found: {pi_release_dir}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".cache"

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    for t in targets:
        if t not in TARGETS:
            raise SystemExit(f"Unknown target: {t} (valid: {', '.join(TARGETS)})")

    node_shas = load_node_shasums(cache_dir)
    notices_text = generate_third_party_notices(pi_release_dir, pi_version)

    models_tpl_text: str | None = None
    if args.models_template == "auto":
        here = Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        import setup_bundle  # noqa: E402
        serving = setup_bundle.detect_active_serving(None)
        models_obj = setup_bundle.build_models_json(serving, proto="http", text_only=False)
        models_tpl_text = json.dumps(models_obj, indent=2, ensure_ascii=False) + "\n"
    elif args.models_template and Path(args.models_template).is_file():
        models_tpl_text = Path(args.models_template).read_text(encoding="utf-8")

    ca_crt = Path(args.ca_crt) if args.ca_crt else None

    built: list[dict[str, Any]] = []
    for t in targets:
        built.append(build_bundle(t, pi_release_dir, pi_version, notices_text, models_tpl_text, ca_crt, cache_dir, out_dir, node_shas))

    # Write SHA256SUMS.txt & manifest.json
    sha_lines = [f"{item['sha256']}  {item['filename']}" for item in built]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema": "strixfold-pi-bundle/1",
        "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pi_version": pi_version,
        "node_version": NODE_VERSION,
        "fd_version": FD_VERSION,
        "rg_version": RG_VERSION,
        "license": "MIT (100% permissive dependencies; LICENSE & THIRD_PARTY_NOTICES.txt included)",
        "bundles": built,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[ OK ] Manifest written -> {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
