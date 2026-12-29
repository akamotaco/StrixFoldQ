#!/usr/bin/env python3
"""Zero-dependency RFC 6455 WebSocket + multiplexed HTTP tunnel protocol & HTTP/1.1 helpers.

Uses only the Python standard library (Python 3.10+) so the relay server runs cleanly
on Windows (alongside IIS) and Linux without pip dependencies.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import ssl
import struct
from pathlib import Path
from typing import AsyncIterator

WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# WebSocket opcodes (RFC 6455)
OP_CONT = 0x0
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA

# Multiplexed binary tunnel frame types: struct.pack(">BI", msg_type, stream_id) + payload
MSG_REQ_START = 1    # JSON: {"method", "path", "headers": [[k, v], ...]}
MSG_REQ_BODY = 2     # raw body bytes
MSG_REQ_END = 3      # empty
MSG_RESP_START = 4   # JSON: {"status": int, "reason": str, "headers": [[k, v], ...]}
MSG_RESP_BODY = 5    # raw body bytes (streamed immediately, 0 buffering)
MSG_RESP_END = 6     # empty
MSG_STREAM_ERR = 7   # UTF-8 error string
MSG_CANCEL = 8       # empty (client disconnected -> abort upstream)

TUNNEL_HDR = struct.Struct(">BI")

MAX_HEADER_BYTES = 128 * 1024
DEFAULT_MAX_BODY_BYTES = 136 * 1024 * 1024  # 136 MiB (comfortably covers 128 MiB multimodal/agent JSON)
STREAM_CHUNK_SIZE = 32768

HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
})


class ProtocolError(Exception):
    """Raised on malformed HTTP or WebSocket framing."""


class BodyTooLargeError(Exception):
    """Raised when an HTTP request body exceeds the configured limit."""


def is_truthy(value: str | None, *, default: bool = False) -> bool:
    """Parse common boolean env/config strings ('1','true','yes','on' vs '0','false','no','off')."""
    if value is None:
        return default
    v = value.strip().lower()
    if not v:
        return default
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse key=value pairs from a .env file without mutating os.environ."""
    p = Path(path)
    loaded: dict[str, str] = {}
    if not p.is_file():
        return loaded
    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        loaded[key] = val
    return loaded


def load_dotenv(path: str | Path) -> dict[str, str]:
    """Load key=value pairs from a .env file into os.environ (without overwriting existing vars)."""
    loaded = parse_env_file(path)
    for key, val in loaded.items():
        os.environ.setdefault(key, val)
    return loaded


def ws_accept_key(sec_key: str) -> str:
    digest = hashlib.sha1((sec_key.strip() + WS_MAGIC).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _xor_mask(data: bytes, mask_key: bytes) -> bytes:
    """Fast RFC 6455 XOR masking using big-integer arithmetic (zero third-party deps)."""
    n = len(data)
    if n == 0:
        return b""
    rem = n & 3
    full = n - rem
    out = bytearray(n)
    if full:
        reps = full // 4
        mask_int = int.from_bytes(mask_key * reps, "big")
        data_int = int.from_bytes(data[:full], "big")
        out[:full] = (data_int ^ mask_int).to_bytes(full, "big")
    for i in range(rem):
        out[full + i] = data[full + i] ^ mask_key[i]
    return bytes(out)


def encode_ws_frame(opcode: int, payload: bytes = b"", *, mask: bool = False) -> bytes:
    n = len(payload)
    b0 = 0x80 | (opcode & 0x0F)  # FIN=1
    mask_bit = 0x80 if mask else 0x00
    if n < 126:
        header = bytes([b0, mask_bit | n])
    elif n < 65536:
        header = struct.pack("!BBH", b0, mask_bit | 126, n)
    else:
        header = struct.pack("!BBQ", b0, mask_bit | 127, n)
    if mask:
        key = os.urandom(4)
        return header + key + _xor_mask(payload, key)
    return header + payload


async def ws_send(
    writer: asyncio.StreamWriter,
    lock: asyncio.Lock,
    opcode: int,
    payload: bytes = b"",
    *,
    mask: bool = False,
) -> None:
    frame = encode_ws_frame(opcode, payload, mask=mask)
    async with lock:
        writer.write(frame)
        await writer.drain()


async def ws_read_message(
    reader: asyncio.StreamReader,
    *,
    expect_masked: bool,
    max_payload: int = 8 * 1024 * 1024,
    on_control=None,
) -> tuple[int, bytes] | None:
    """Read one complete RFC 6455 message (handling fragmentation & interleaved control frames). Returns None on EOF."""
    frag_opcode: int | None = None
    frag_buf = bytearray()

    async def _read_exact(n: int) -> bytes:
        try:
            return await reader.readexactly(n)
        except asyncio.IncompleteReadError as exc:
            raise ProtocolError("Truncated WebSocket frame") from exc

    while True:
        try:
            hdr = await reader.readexactly(2)
        except asyncio.IncompleteReadError as exc:
            if not exc.partial and frag_opcode is None:
                return None
            raise ProtocolError("Truncated WebSocket frame header") from exc

        b0, b1 = hdr[0], hdr[1]
        fin = (b0 & 0x80) != 0
        opcode = b0 & 0x0F
        masked = (b1 & 0x80) != 0
        length = b1 & 0x7F

        if masked != expect_masked:
            raise ProtocolError(f"WebSocket mask mismatch (got {masked}, expected {expect_masked})")

        if opcode >= 0x8 and (not fin or length > 125):
            raise ProtocolError("Invalid RFC 6455 control frame")

        if length == 126:
            length = struct.unpack("!H", await _read_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await _read_exact(8))[0]

        if length > max_payload:
            raise ProtocolError(f"WebSocket frame too large ({length} > {max_payload})")

        mask_key = await _read_exact(4) if masked else b""
        payload = await _read_exact(length) if length else b""
        if masked and payload:
            payload = _xor_mask(payload, mask_key)

        # Control frames (PING/PONG/CLOSE) may arrive interleaved inside fragmented messages
        if opcode >= 0x8:
            if frag_opcode is not None and on_control is not None and opcode != OP_CLOSE:
                await on_control(opcode, payload)
                continue
            return opcode, payload

        if opcode == OP_CONT:
            if frag_opcode is None:
                raise ProtocolError("Unexpected WebSocket continuation frame")
            frag_buf.extend(payload)
            if len(frag_buf) > max_payload:
                raise ProtocolError("Fragmented WebSocket message too large")
            if fin:
                return frag_opcode, bytes(frag_buf)
        else:
            if frag_opcode is not None:
                raise ProtocolError("Unexpected data frame during fragmented WebSocket message")
            if fin:
                return opcode, payload
            frag_opcode = opcode
            frag_buf = bytearray(payload)


def pack_tunnel_msg(msg_type: int, stream_id: int, payload: bytes = b"") -> bytes:
    return TUNNEL_HDR.pack(msg_type, stream_id) + payload


def unpack_tunnel_msg(data: bytes) -> tuple[int, int, bytes]:
    if len(data) < TUNNEL_HDR.size:
        raise ProtocolError("Tunnel message shorter than header")
    msg_type, stream_id = TUNNEL_HDR.unpack_from(data, 0)
    return msg_type, stream_id, data[TUNNEL_HDR.size:]


async def read_http_head(
    reader: asyncio.StreamReader,
    *,
    max_bytes: int = MAX_HEADER_BYTES,
) -> tuple[str, list[tuple[str, str]], dict[str, str]] | None:
    """Read HTTP/1.x start-line and headers. Returns None on clean EOF before any bytes."""
    raw = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            if not raw:
                return None
            raise ProtocolError("Truncated HTTP header block")
        raw.extend(line)
        if len(raw) > max_bytes:
            raise ProtocolError("HTTP header too large")
        if line in (b"\r\n", b"\n"):
            break

    lines = raw.decode("iso-8859-1").splitlines()
    if not lines:
        return None
    start_line = lines[0]
    raw_headers: list[tuple[str, str]] = []
    hdr_map: dict[str, str] = {}
    for ln in lines[1:]:
        if not ln or ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        ks, vs = k.strip(), v.strip()
        raw_headers.append((ks, vs))
        lk = ks.lower()
        # Preserve multiple Cookie / Set-Cookie values appropriately
        if lk == "cookie" and lk in hdr_map:
            hdr_map[lk] = f"{hdr_map[lk]}; {vs}"
        else:
            hdr_map[lk] = vs
    return start_line, raw_headers, hdr_map


async def read_http_response_head(
    reader: asyncio.StreamReader,
    *,
    max_bytes: int = MAX_HEADER_BYTES,
) -> tuple[str, list[tuple[str, str]], dict[str, str]] | None:
    """Read final HTTP/1.x response head, transparently skipping any 1xx interim responses (e.g. 100 Continue)."""
    for _ in range(8):
        head = await read_http_head(reader, max_bytes=max_bytes)
        if head is None:
            return None
        sp = head[0].split(" ", 2)
        if len(sp) >= 2 and len(sp[1]) == 3 and sp[1].isdigit():
            code = int(sp[1])
            if 100 <= code < 200 and code != 101:
                continue
        return head
    raise ProtocolError("Too many 1xx interim responses")


async def iter_http_body(
    reader: asyncio.StreamReader,
    hdr_map: dict[str, str],
    *,
    max_bytes: int = DEFAULT_MAX_BODY_BYTES,
    read_until_eof: bool = False,
) -> AsyncIterator[bytes]:
    """Yield decoded body bytes from chunked, Content-Length, or EOF-delimited HTTP streams."""
    te = hdr_map.get("transfer-encoding", "").lower()
    total = 0

    if "chunked" in te:
        empty_lines = 0
        while True:
            size_line = await reader.readline()
            if not size_line:
                raise ProtocolError("Truncated chunked stream")
            chunk_hex = size_line.split(b";", 1)[0].strip()
            if not chunk_hex:
                empty_lines += 1
                if empty_lines > 4:
                    raise ProtocolError("Too many empty lines in chunked stream")
                continue
            empty_lines = 0
            if chunk_hex.startswith((b"-", b"+")):
                raise ProtocolError(f"Invalid chunk size: {chunk_hex!r}")
            try:
                chunk_len = int(chunk_hex, 16)
            except ValueError as exc:
                raise ProtocolError(f"Invalid chunk size: {chunk_hex!r}") from exc
            if chunk_len == 0:
                trailer_bytes = 0
                for _ in range(128):
                    trailer = await reader.readline()
                    trailer_bytes += len(trailer)
                    if trailer_bytes > MAX_HEADER_BYTES:
                        raise ProtocolError("Chunked trailer too large")
                    if trailer in (b"\r\n", b"\n", b""):
                        break
                return
            rem = chunk_len
            while rem > 0:
                data = await reader.read(min(STREAM_CHUNK_SIZE, rem))
                if not data:
                    raise ProtocolError("Unexpected EOF inside chunk")
                total += len(data)
                if max_bytes > 0 and total > max_bytes:
                    raise BodyTooLargeError(f"Body exceeds {max_bytes} bytes")
                rem -= len(data)
                yield data
            # Consume trailing CRLF after chunk payload
            try:
                crlf = await reader.readexactly(2)
            except asyncio.IncompleteReadError as exc:
                raise ProtocolError("Truncated CRLF after chunk") from exc
            if crlf != b"\r\n":
                raise ProtocolError("Missing CRLF after chunk")
        return

    cl = hdr_map.get("content-length")
    if cl is not None:
        try:
            rem = int(cl)
        except ValueError as exc:
            raise ProtocolError(f"Invalid Content-Length: {cl!r}") from exc
        if rem < 0:
            raise ProtocolError("Negative Content-Length")
        if max_bytes > 0 and rem > max_bytes:
            raise BodyTooLargeError(f"Content-Length {rem} exceeds {max_bytes} bytes")
        while rem > 0:
            data = await reader.read(min(STREAM_CHUNK_SIZE, rem))
            if not data:
                raise ProtocolError("Unexpected EOF inside fixed-length body")
            rem -= len(data)
            yield data
        return

    if read_until_eof:
        while True:
            data = await reader.read(STREAM_CHUNK_SIZE)
            if not data:
                return
            total += len(data)
            if max_bytes > 0 and total > max_bytes:
                raise BodyTooLargeError(f"Body exceeds {max_bytes} bytes")
            yield data


def strip_hop_headers(headers: list[tuple[str, str]]) -> list[tuple[str, str]]:
    extra_hop: set[str] = set()
    for k, v in headers:
        if k.lower() == "connection":
            for tok in v.split(","):
                t = tok.strip().lower()
                if t:
                    extra_hop.add(t)
    blocked = HOP_BY_HOP_HEADERS | extra_hop
    return [(k, v) for k, v in headers if k.lower() not in blocked]


def encode_http_chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"


class GracefulResetProtocol(asyncio.StreamReaderProtocol):
    """Preserve already-received (or still kernel-buffered) upstream HTTP error bytes
    when an early upstream rejection + write-side TCP RST tears down the transport."""

    def __init__(self, stream_reader: asyncio.StreamReader, loop: asyncio.AbstractEventLoop):
        super().__init__(stream_reader, loop=loop)
        self._got_data = False
        self.allow_reset = True

    def data_received(self, data: bytes) -> None:
        if data:
            self._got_data = True
        super().data_received(data)

    def connection_lost(self, exc: BaseException | None) -> None:
        if self.allow_reset and isinstance(exc, (ConnectionResetError, BrokenPipeError)):
            transport = self._transport
            sock = transport.get_extra_info("socket") if transport is not None else None
            raw_sock = getattr(sock, "_sock", sock)
            if raw_sock is not None and hasattr(raw_sock, "recv") and transport.get_extra_info("sslcontext") is None:
                try:
                    while True:
                        chunk = raw_sock.recv(65536)
                        if not chunk:
                            break
                        self._got_data = True
                        if self._stream_reader is not None:
                            self._stream_reader.feed_data(chunk)
                except Exception:
                    pass
            if self._got_data:
                super().connection_lost(None)
                return
        super().connection_lost(exc)


async def open_upstream_connection(
    host: str, port: int, *, ssl_ctx: ssl.SSLContext | None = None
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=1024 * 1024, loop=loop)
    protocol = GracefulResetProtocol(reader, loop=loop)
    transport, _ = await loop.create_connection(lambda: protocol, host, port, ssl=ssl_ctx)
    writer = asyncio.StreamWriter(transport, protocol, reader, loop)
    return reader, writer


async def race_body_and_response_head(
    up_reader: asyncio.StreamReader,
    up_writer: asyncio.StreamWriter,
    body_coro=None,
    *,
    timeout_s: float = 1800.0,
) -> tuple[tuple[str, list[tuple[str, str]], dict[str, str]] | None, bool]:
    """Upload request body (if any) concurrently with reading upstream response head.

    Allows early upstream rejections (e.g. 400/413/429) to abort body streaming without losing
    the backend's JSON error to a write-side TCP RST. Clears GracefulResetProtocol.allow_reset
    once both the request body and response head have completed cleanly.
    Returns (response_head, body_complete).
    """
    body_complete = body_coro is None
    resp_head_task: asyncio.Task | None = None
    body_task: asyncio.Task | None = None
    try:
        resp_head_task = asyncio.create_task(read_http_response_head(up_reader))
        if body_coro is not None:
            body_task = asyncio.create_task(body_coro)
            done, _ = await asyncio.wait({body_task, resp_head_task}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                body_task.cancel()
                resp_head_task.cancel()
                for t in (body_task, resp_head_task):
                    try:
                        await t
                    except BaseException:
                        pass
                raise asyncio.TimeoutError("Timed out waiting for request body / upstream response head")
            if resp_head_task in done:
                if not body_task.done():
                    body_task.cancel()
                    try:
                        await body_task
                    except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError, EOFError):
                        pass
                elif not body_task.cancelled() and body_task.exception() is None:
                    body_complete = True
                head = resp_head_task.result()
            else:
                b_exc = body_task.exception()
                if b_exc is None:
                    body_complete = True
                    head = await asyncio.wait_for(resp_head_task, timeout=timeout_s)
                elif isinstance(b_exc, (ConnectionResetError, BrokenPipeError)):
                    head = await asyncio.wait_for(resp_head_task, timeout=10.0)
                else:
                    resp_head_task.cancel()
                    try:
                        await resp_head_task
                    except BaseException:
                        pass
                    raise b_exc
        else:
            head = await asyncio.wait_for(resp_head_task, timeout=timeout_s)
    finally:
        for t in (body_task, resp_head_task):
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except BaseException:
                    pass

    if head is not None and body_complete and hasattr(up_writer.transport, "get_protocol"):
        proto = up_writer.transport.get_protocol()
        if hasattr(proto, "allow_reset"):
            proto.allow_reset = False
    return head, body_complete


async def graceful_early_close(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """RFC 9112 §9.6 half-close + brief drain so early error responses are not wiped by TCP RST."""
    try:
        if writer.can_write_eof():
            writer.write_eof()
    except Exception:
        pass
    deadline = asyncio.get_running_loop().time() + 1.0
    while True:
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0:
            break
        try:
            chunk = await asyncio.wait_for(reader.read(65536), timeout=min(0.25, rem))
            if not chunk:
                break
        except Exception:
            break
