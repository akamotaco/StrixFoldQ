#!/usr/bin/env python3
"""Standard OpenAI & Anthropic multimodal image input guard for StrixFold proxies & relays.

Zero required external dependencies (Python 3.10+ stdlib only):
  - Pure-stdlib dimension parser for PNG, JPEG, GIF, and WEBP headers.
  - Optional deterministic downscaling when Pillow (PIL) is installed (`max_dim > 0`),
    with an in-memory SHA-256 LRU cache so repeated conversation turns emit identical
    base64 bytes (preserving backend BLAKE3 image-memo and KV prefix cache hits).
  - Newest-first budget enforcement (`max_images`, `max_pixels`) across both OpenAI
    Chat Completions (`image_url` data URIs) and Anthropic Messages (`image` base64
    blocks, including nested `tool_result.content` lists). Oldest overflowing images
    are replaced with a compact text placeholder instead of failing with HTTP 400.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

try:
    from PIL import Image as _PILImage

    HAS_PILLOW = True
except Exception:
    _PILImage = None
    HAS_PILLOW = False

_SINGLE_IMAGE_MAX_PIXELS = 134_217_728  # 128 Mi pixels per single image (matches picture_png.zig DOS guard)
DEFAULT_MAX_IMAGE_PIXELS = 268_435_456   # 256 Mi pixels per request (pairs with 96K image tokens: ~100+ FHD images)
DEFAULT_MAX_IMAGE_TOKENS = 98_304        # matches StrixFold MAX_IMAGE_TOKENS=98304 (960 MiB/rank)
DEFAULT_MAX_IMAGES = 128
DEFAULT_MAX_IMAGE_DIM = 1680            # close to DeepSeek ViT 1024-token cap (~1764x980 / ~1302x1302)
DEFAULT_CACHE_ENTRIES = 512

IMAGE_GUARD_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/messages",
    "/api/chat/completions",
})

_DATA_URI_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.*)$", re.DOTALL)
_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
})


def parse_image_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Return `(width, height)` for PNG, GIF, JPEG, or WEBP bytes using pure stdlib."""
    n = len(raw)
    if n < 10:
        return None
    # PNG
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and n >= 24:
        w, h = struct.unpack(">II", raw[16:24])
        return (w, h) if w > 0 and h > 0 else None
    # GIF
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw[6:10])
        return (w, h) if w > 0 and h > 0 else None
    # WEBP
    if n >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk = raw[12:16]
        if chunk == b"VP8X" and n >= 30:
            w = 1 + int.from_bytes(raw[24:27], "little")
            h = 1 + int.from_bytes(raw[27:30], "little")
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8 " and n >= 30 and raw[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", raw[26:30])
            w &= 0x3FFF
            h &= 0x3FFF
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8L" and n >= 25 and raw[20] == 0x2F:
            bits = struct.unpack("<I", raw[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return (w, h) if w > 0 and h > 0 else None
    # JPEG
    if raw[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= n:
            if raw[i] != 0xFF:
                i += 1
                continue
            while i < n and raw[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = raw[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in _JPEG_SOF_MARKERS and seg_len >= 7:
                h, w = struct.unpack(">HH", raw[i + 3 : i + 7])
                return (w, h) if w > 0 and h > 0 else None
            i += seg_len
    return None


def estimate_image_tokens(
    width0: int,
    height0: int,
    *,
    patch: int = 14,
    ratio: int = 3,
    max_tokens: int = 1024,
    min_pixels: int = 544 * 544,
) -> int:
    """Exact DeepSeek-V4.1 ViT span token count (1:1 port of picture.zig:plan).

    Returns `max_tokens` (1024) conservatively when dimensions are unknown.
    """
    if width0 <= 0 or height0 <= 0:
        return max_tokens
    width = float(width0)
    height = float(height0)
    area = width0 * height0
    if 0 < area < min_pixels:
        sc = (min_pixels / float(area)) ** 0.5
        width = float(math.trunc(width * sc))
        height = float(math.trunc(height * sc))
    best_w = math.ceil(width / patch) * patch
    best_h = math.ceil(height / patch) * patch
    n_llm_h = math.ceil((best_h / patch) / ratio)
    n_llm_w = math.ceil((best_w / patch) / ratio)
    span = n_llm_h * (n_llm_w + 1) + 2
    if span > max_tokens:
        r = height / width
        max_w = math.sqrt((max_tokens - 2) / r + 0.25) - 0.5
        max_h = max_w * r
        cell = patch * ratio
        if max_w < 1.0:
            best_h = ((max_tokens - 2) // 2) * cell
            best_w = cell
        elif max_h < 1.0:
            best_h = cell
            best_w = (max_tokens - 3) * cell
        else:
            beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
            best_h = int(math.floor(height * beta / patch)) * patch
            best_w = int(math.floor(width * beta / patch)) * patch
        n_llm_h = math.ceil((best_h / patch) / ratio)
        n_llm_w = math.ceil((best_w / patch) / ratio)
        span = n_llm_h * (n_llm_w + 1) + 2
    return span


@dataclass
class GuardResult:
    body: bytes
    modified: bool = False
    total_images: int = 0
    kept_images: int = 0
    resized_images: int = 0
    pruned_images: int = 0
    kept_pixels: int = 0
    kept_tokens: int = 0


@dataclass
class _ImageRef:
    container: list[Any]
    index: int
    kind: str  # "openai" | "anthropic"
    media_type: str
    b64_data: str
    width: int = 0
    height: int = 0
    tokens: int = 0
    resized: bool = False

    @property
    def pixels(self) -> int:
        return self.width * self.height


class ImageGuard:
    """Thread-safe OpenAI/Anthropic request image guard (optional resize + count/pixel/token pruning)."""

    def __init__(
        self,
        *,
        max_images: int = DEFAULT_MAX_IMAGES,
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
        max_tokens: int = DEFAULT_MAX_IMAGE_TOKENS,
        max_dim: int = DEFAULT_MAX_IMAGE_DIM,
        cache_entries: int = DEFAULT_CACHE_ENTRIES,
    ) -> None:
        self.max_images = max(0, int(max_images))
        self.max_pixels = max(0, int(max_pixels))
        self.max_tokens = max(0, int(max_tokens))
        self.max_dim = max(0, int(max_dim))
        self._cache_cap = max(0, int(cache_entries))
        self._lock = threading.Lock()
        # (sha256_digest, max_dim, media_type) -> (out_media_type, out_b64, w, h, resized)
        self._cache: OrderedDict[tuple[bytes, int, str], tuple[str, str, int, int, bool]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return (self.max_images > 0) or (self.max_pixels > 0) or (self.max_tokens > 0) or (self.max_dim > 0 and HAS_PILLOW)

    def should_inspect(self, method: str, path_only: str, content_type: str) -> bool:
        if not self.enabled:
            return False
        if method.upper() != "POST":
            return False
        if path_only not in IMAGE_GUARD_PATHS:
            return False
        return "json" in (content_type or "").lower()

    def _inspect_and_maybe_resize(self, media_type: str, b64_data: str) -> tuple[str, str, int, int, bool]:
        """Inspect dimensions and deterministically downscale if `max(w, h) > self.max_dim` and Pillow is available."""
        b64_clean = b64_data.strip()
        digest = hashlib.sha256(b64_clean.encode("ascii", errors="ignore")).digest()
        key = (digest, self.max_dim, media_type.lower())
        if self._cache_cap > 0:
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
                    return hit

        try:
            raw = base64.b64decode(b64_clean, validate=False)
        except Exception:
            return (media_type, b64_data, 0, 0, False)

        dims = parse_image_dimensions(raw)
        w, h = dims if dims is not None else (0, 0)
        out_mt = media_type
        out_b64 = b64_data
        resized = False

        if HAS_PILLOW and self.max_dim > 0:
            need_open = (dims is None) or (max(w, h) > self.max_dim)
            if need_open:
                try:
                    # Guard against single-image decompression bombs (> 128M pixels) before PIL unpacks
                    if w * h <= _SINGLE_IMAGE_MAX_PIXELS:
                        with _PILImage.open(io.BytesIO(raw)) as im:
                            w, h = im.size
                            if max(w, h) > self.max_dim and (w * h <= _SINGLE_IMAGE_MAX_PIXELS):
                                scale = self.max_dim / float(max(w, h))
                                nw = max(1, int(round(w * scale)))
                                nh = max(1, int(round(h * scale)))
                                resample = getattr(_PILImage, "Resampling", _PILImage).LANCZOS
                                im_resized = im.resize((nw, nh), resample)
                                buf = io.BytesIO()
                                mt_l = media_type.lower()
                                if "jpeg" in mt_l or "jpg" in mt_l:
                                    if im_resized.mode not in ("RGB", "L"):
                                        im_resized = im_resized.convert("RGB")
                                    im_resized.save(buf, format="JPEG", quality=90, optimize=False)
                                    out_mt = "image/jpeg"
                                elif "webp" in mt_l:
                                    im_resized.save(buf, format="WEBP", quality=90)
                                    out_mt = "image/webp"
                                else:
                                    im_resized.save(buf, format="PNG", compress_level=6)
                                    out_mt = "image/png"
                                out_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                                w, h = nw, nh
                                resized = True
                except Exception:
                    pass

        res = (out_mt, out_b64, w, h, resized)
        if self._cache_cap > 0:
            with self._lock:
                self._cache[key] = res
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_cap:
                    self._cache.popitem(last=False)
        return res

    def _collect_refs(self, messages: Any, out: list[_ImageRef]) -> None:
        if not isinstance(messages, list):
            return
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            self._collect_content(msg.get("content"), out)

    def _collect_content(self, content: Any, out: list[_ImageRef]) -> None:
        if not isinstance(content, list):
            return
        for idx, item in enumerate(content):
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "image_url":
                iu = item.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else (iu if isinstance(iu, str) else None)
                if isinstance(url, str):
                    m = _DATA_URI_RE.match(url.strip())
                    if m:
                        out.append(_ImageRef(content, idx, "openai", m.group(1), m.group(2)))
            elif itype == "image":
                src = item.get("source")
                if isinstance(src, dict) and src.get("type") == "base64":
                    data = src.get("data")
                    mt = src.get("media_type") or "image/png"
                    if isinstance(data, str):
                        out.append(_ImageRef(content, idx, "anthropic", str(mt), data))
            elif itype == "tool_result":
                # Anthropic tool_result blocks frequently carry screenshots inside nested content lists
                self._collect_content(item.get("content"), out)

    def process_json_body(self, raw_body: bytes) -> GuardResult:
        """Fast-path inspects a JSON chat body; returns original bytes untouched if no changes needed."""
        if not self.enabled or not raw_body:
            return GuardResult(body=raw_body)
        # Zero-cost fast path for text-only requests (even 524K context prompts): skip JSON parsing completely
        if (b'"image_url"' not in raw_body) and (b'"image"' not in raw_body):
            return GuardResult(body=raw_body)

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return GuardResult(body=raw_body)
        if not isinstance(payload, dict):
            return GuardResult(body=raw_body)

        refs: list[_ImageRef] = []
        self._collect_refs(payload.get("messages"), refs)
        if not refs:
            return GuardResult(body=raw_body)

        resized_cnt = 0
        for ref in refs:
            mt, new_b64, w, h, did_resize = self._inspect_and_maybe_resize(ref.media_type, ref.b64_data)
            ref.media_type = mt
            ref.b64_data = new_b64
            ref.width = w
            ref.height = h
            ref.tokens = estimate_image_tokens(w, h)
            ref.resized = did_resize
            if did_resize:
                resized_cnt += 1
                item = ref.container[ref.index]
                if ref.kind == "openai":
                    iu = item.get("image_url")
                    new_url = f"data:{mt};base64,{new_b64}"
                    if isinstance(iu, dict):
                        iu["url"] = new_url
                    else:
                        item["image_url"] = {"url": new_url}
                else:
                    src = item["source"]
                    src["media_type"] = mt
                    src["data"] = new_b64

        total = len(refs)
        total_px = sum(r.pixels for r in refs)
        total_tok = sum(r.tokens for r in refs)
        over_count = (self.max_images > 0) and (total > self.max_images)
        over_pixels = (self.max_pixels > 0) and (total_px > self.max_pixels)
        over_tokens = (self.max_tokens > 0) and (total_tok > self.max_tokens)

        pruned_cnt = 0
        kept_cnt = total
        kept_px = total_px
        kept_tok = total_tok

        if over_count or over_pixels or over_tokens:
            keep_flags = [False] * total
            kept_cnt = 0
            kept_px = 0
            kept_tok = 0
            # Keep newest images first until image count, cumulative pixel, or image-token budget is reached
            for i in range(total - 1, -1, -1):
                px = refs[i].pixels
                tk = refs[i].tokens
                if self.max_images > 0 and kept_cnt + 1 > self.max_images:
                    continue
                if self.max_pixels > 0 and kept_px + px > self.max_pixels:
                    # If even the single newest image alone exceeds max_pixels, pass it through
                    # so the backend emits its standard single-image error instead of dropping everything
                    if kept_cnt == 0 and i == total - 1:
                        keep_flags[i] = True
                        kept_cnt = 1
                        kept_px = px
                        kept_tok = tk
                    continue
                if self.max_tokens > 0 and kept_tok + tk > self.max_tokens:
                    if kept_cnt == 0 and i == total - 1:
                        keep_flags[i] = True
                        kept_cnt = 1
                        kept_px = px
                        kept_tok = tk
                    continue
                keep_flags[i] = True
                kept_cnt += 1
                kept_px += px
                kept_tok += tk

            for i, ref in enumerate(refs):
                if not keep_flags[i]:
                    pruned_cnt += 1
                    ref.container[ref.index] = {
                        "type": "text",
                        "text": f"[이전 이미지 생략됨 ({i + 1}/{total}) — 요청당 이미지/픽셀/토큰 한도 유지]",
                    }

        if resized_cnt == 0 and pruned_cnt == 0:
            return GuardResult(
                body=raw_body,
                modified=False,
                total_images=total,
                kept_images=kept_cnt,
                kept_pixels=kept_px,
                kept_tokens=kept_tok,
            )

        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return GuardResult(
            body=encoded,
            modified=True,
            total_images=total,
            kept_images=kept_cnt,
            resized_images=resized_cnt,
            pruned_images=pruned_cnt,
            kept_pixels=kept_px,
            kept_tokens=kept_tok,
        )
