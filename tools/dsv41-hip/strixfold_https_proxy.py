#!/usr/bin/env python3
"""Lightweight zero-dependency TLS 1.2/1.3 + API Key streaming reverse proxy for StrixFold.

Listens on 0.0.0.0:8443 (HTTPS) and forwards authenticated requests to 127.0.0.1:18080
with zero SSE buffering, chunked transfer support, large multimodal payload support,
and constant-time Bearer / x-api-key validation.
"""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import signal
import ssl
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent / "relay"):
    if (_cand / "protocol.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from protocol import (  # noqa: E402
    BodyTooLargeError,
    DEFAULT_MAX_BODY_BYTES,
    MAX_HEADER_BYTES,
    ProtocolError,
    graceful_early_close,
    iter_http_body,
    open_upstream_connection as open_upstream,
    read_http_head,
)
from image_guard import (  # noqa: E402
    DEFAULT_MAX_IMAGES,
    DEFAULT_MAX_IMAGE_DIM,
    DEFAULT_MAX_IMAGE_PIXELS,
    DEFAULT_MAX_IMAGE_TOKENS,
    ImageGuard,
)

CHUNK_SIZE = 16384
UPSTREAM_TIMEOUT = 1800.0  # allow long 524K prefill waits


def load_api_keys(key_file: str) -> list[str]:
    p = Path(key_file)
    if not p.is_file():
        raise FileNotFoundError(f"API key file not found: {key_file}")
    keys = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]
    if not keys:
        raise ValueError(f"API key file is empty: {key_file}")
    return keys


def check_auth(headers: dict[str, str], valid_keys: list[str]) -> bool:
    cand = ""
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        cand = auth[7:].strip()
    elif "x-api-key" in headers:
        cand = headers["x-api-key"].strip()
    if not cand:
        return False
    return any(hmac.compare_digest(cand, k) for k in valid_keys)


async def send_json(writer: asyncio.StreamWriter, status: int, reason: str, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    resp = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Access-Control-Allow-Origin: *\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body
    writer.write(resp)
    await writer.drain()


async def relay_chunked_body(reader: asyncio.StreamReader, up_writer: asyncio.StreamWriter) -> None:
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        if up_writer.is_closing():
            raise BrokenPipeError("Upstream closed during chunked body")
        up_writer.write(size_line)
        chunk_hex = size_line.split(b";", 1)[0].strip()
        chunk_len = int(chunk_hex, 16)
        if chunk_len == 0:
            while True:
                trailer = await reader.readline()
                if up_writer.is_closing():
                    raise BrokenPipeError("Upstream closed during chunked trailer")
                up_writer.write(trailer)
                if trailer in (b"\r\n", b"\n", b""):
                    break
            await up_writer.drain()
            break
        rem = chunk_len + 2  # payload + CRLF
        while rem > 0:
            data = await reader.read(min(CHUNK_SIZE, rem))
            if not data:
                raise EOFError("Truncated chunked request body")
            if up_writer.is_closing():
                raise BrokenPipeError("Upstream closed during chunked body")
            up_writer.write(data)
            rem -= len(data)
        await up_writer.drain()


async def relay_fixed_body(reader: asyncio.StreamReader, up_writer: asyncio.StreamWriter, length: int) -> None:
    rem = length
    pending = 0
    while rem > 0:
        data = await reader.read(min(CHUNK_SIZE, rem))
        if not data:
            raise EOFError("Truncated request body")
        if up_writer.is_closing():
            raise BrokenPipeError("Upstream closed during fixed body")
        up_writer.write(data)
        rem -= len(data)
        pending += len(data)
        if pending >= 256 * 1024:
            await up_writer.drain()
            pending = 0
    if pending > 0:
        await up_writer.drain()


class ProxyServer:
    def __init__(
        self,
        upstream_host: str,
        upstream_port: int,
        valid_keys: list[str],
        *,
        image_guard: ImageGuard | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        image_pixels_file: str = "",
        image_tokens_file: str = "",
    ):
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.valid_keys = valid_keys
        self.image_guard = image_guard
        self.max_body_bytes = max_body_bytes
        self.image_pixels_file = image_pixels_file
        self.image_tokens_file = image_tokens_file
        self._pixels_file_mtime: int = -1
        self._tokens_file_mtime: int = -1

    def _sync_image_limits(self) -> None:
        if self.image_guard is None:
            return
        if self.image_pixels_file:
            try:
                st = os.stat(self.image_pixels_file)
                if st.st_mtime_ns != self._pixels_file_mtime:
                    self._pixels_file_mtime = st.st_mtime_ns
                    val = Path(self.image_pixels_file).read_text(encoding="utf-8").strip()
                    if val.isdigit():
                        n = int(val)
                        if n >= 0:
                            self.image_guard.max_pixels = n if n > 0 else DEFAULT_MAX_IMAGE_PIXELS
            except OSError:
                pass
        if self.image_tokens_file:
            try:
                st = os.stat(self.image_tokens_file)
                if st.st_mtime_ns != self._tokens_file_mtime:
                    self._tokens_file_mtime = st.st_mtime_ns
                    val = Path(self.image_tokens_file).read_text(encoding="utf-8").strip()
                    if val.isdigit():
                        n = int(val)
                        if n >= 0:
                            self.image_guard.max_tokens = n if n > 0 else DEFAULT_MAX_IMAGE_TOKENS
            except OSError:
                pass

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        up_writer: asyncio.StreamWriter | None = None
        body_task: asyncio.Task | None = None
        resp_head_task: asyncio.Task | None = None
        try:
            head = await asyncio.wait_for(read_http_head(reader), timeout=30.0)
            if head is None:
                return
            req_line, raw_headers, hdr_map = head
            parts = req_line.split(" ", 2)
            if len(parts) < 3:
                await send_json(writer, 400, "Bad Request", {"error": {"message": "Malformed HTTP request line"}})
                return
            method, target, version = parts
            path_only = target.split("?", 1)[0]

            te = hdr_map.get("transfer-encoding", "").lower()
            cl_raw = hdr_map.get("content-length")
            cl_int = 0
            if cl_raw is not None:
                try:
                    cl_int = max(0, int(cl_raw.strip()))
                except ValueError:
                    cl_int = 0
            has_req_body = ("chunked" in te) or (cl_int > 0)

            # CORS preflight
            if method == "OPTIONS":
                writer.write(
                    b"HTTP/1.1 204 No Content\r\n"
                    b"Access-Control-Allow-Origin: *\r\n"
                    b"Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                    b"Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version\r\n"
                    b"Content-Length: 0\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                return

            # /health stays open for lightweight liveness checks (proxies status only)
            if path_only == "/health" and method == "GET":
                try:
                    ur, uw = await asyncio.wait_for(
                        asyncio.open_connection(self.upstream_host, self.upstream_port), timeout=3.0
                    )
                    uw.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                    await uw.drain()
                    status_line = await asyncio.wait_for(ur.readline(), timeout=3.0)
                    uw.close()
                    if b" 200 " in status_line:
                        await send_json(writer, 200, "OK", {"status": "ok", "tls": True})
                    else:
                        await send_json(writer, 503, "Service Unavailable", {"status": "backend_not_ready", "tls": True})
                except Exception:
                    await send_json(writer, 503, "Service Unavailable", {"status": "backend_offline", "tls": True})
                return

            # Enforce API key on all other endpoints (/v1/*, /messages*, /responses*, /metrics, etc.)
            if not check_auth(hdr_map, self.valid_keys):
                await send_json(
                    writer,
                    401,
                    "Unauthorized",
                    {"error": {"message": "Invalid or missing API key", "type": "authentication_error"}},
                )
                if has_req_body:
                    await graceful_early_close(reader, writer)
                return

            # Connect to local StrixFold server with reset-safe reader protocol
            try:
                up_reader, up_writer = await asyncio.wait_for(
                    open_upstream(self.upstream_host, self.upstream_port), timeout=10.0
                )
            except Exception as e:
                await send_json(
                    writer,
                    502,
                    "Bad Gateway",
                    {"error": {"message": f"StrixFold backend offline on {self.upstream_host}:{self.upstream_port} ({e})", "type": "server_error"}},
                )
                if has_req_body:
                    await graceful_early_close(reader, writer)
                return

            # Optional OpenAI/Anthropic multimodal image guard (fast-path skips text-only bodies without JSON parse).
            # Syncs per-request max_pixels & max_tokens dynamically with llm.sh via state files.
            self._sync_image_limits()
            guarded_body: bytes | None = None
            want_guard = (
                has_req_body
                and self.image_guard is not None
                and self.image_guard.should_inspect(method, path_only, hdr_map.get("content-type", ""))
                and (("chunked" in te) or (cl_int <= self.max_body_bytes))
            )
            if want_guard:
                try:
                    chunks = bytearray()
                    async for chunk in iter_http_body(reader, hdr_map, max_bytes=self.max_body_bytes):
                        chunks.extend(chunk)
                    raw_bytes = bytes(chunks)
                    gres = await asyncio.to_thread(self.image_guard.process_json_body, raw_bytes)
                    guarded_body = gres.body
                    if gres.modified:
                        print(
                            f"[https-proxy] image-guard: resized={gres.resized_images} pruned={gres.pruned_images} "
                            f"kept={gres.kept_images}/{gres.total_images} "
                            f"pixels={gres.kept_pixels}/{self.image_guard.max_pixels} "
                            f"tokens={gres.kept_tokens}/{self.image_guard.max_tokens}",
                            flush=True,
                        )
                except BodyTooLargeError:
                    lim_mib = max(1, self.max_body_bytes // (1024 * 1024))
                    await send_json(
                        writer,
                        413,
                        "Payload Too Large",
                        {"error": {"message": f"Request body exceeds proxy limit ({lim_mib} MiB)", "type": "invalid_request_error"}},
                    )
                    await graceful_early_close(reader, writer)
                    return

            # Forward request head (strip hop-by-hop connection & auth headers so backend sees clean local request)
            out_lines = [f"{method} {target} HTTP/1.1"]
            for k, v in raw_headers:
                kl = k.lower()
                if kl in ("connection", "keep-alive", "proxy-connection", "authorization", "x-api-key"):
                    continue
                if guarded_body is not None and kl in ("content-length", "transfer-encoding"):
                    continue
                out_lines.append(f"{k}: {v}")
            if guarded_body is not None:
                out_lines.append(f"Content-Length: {len(guarded_body)}")
            out_lines.append("Connection: close")
            up_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("iso-8859-1"))
            await up_writer.drain()

            # Read upstream response head concurrently with body upload so early rejections
            # (e.g. 400 body limit / 429 queue full) stop body writes immediately and deliver
            # the backend's exact HTTP JSON error to the client without TCP RST data loss.
            resp_head_task = asyncio.create_task(read_http_head(up_reader))
            body_complete = (not has_req_body) or (guarded_body is not None)

            if guarded_body is not None:
                async def _send_guarded_body() -> None:
                    view = memoryview(guarded_body)
                    for off in range(0, len(view), 256 * 1024):
                        if up_writer.is_closing():
                            raise BrokenPipeError("Upstream closed during body")
                        up_writer.write(view[off : off + 256 * 1024])
                        await up_writer.drain()

                body_task = asyncio.create_task(_send_guarded_body())
                done, _ = await asyncio.wait({body_task, resp_head_task}, return_when=asyncio.FIRST_COMPLETED)
                if resp_head_task in done:
                    if not body_task.done():
                        body_task.cancel()
                        try:
                            await body_task
                        except (asyncio.CancelledError, BrokenPipeError, ConnectionResetError, EOFError):
                            pass
                    up_head = resp_head_task.result()
                else:
                    body_exc = body_task.exception()
                    if body_exc is None:
                        up_head = await asyncio.wait_for(resp_head_task, timeout=UPSTREAM_TIMEOUT)
                    elif isinstance(body_exc, (BrokenPipeError, ConnectionResetError)):
                        up_head = await asyncio.wait_for(resp_head_task, timeout=10.0)
                    else:
                        resp_head_task.cancel()
                        try:
                            await resp_head_task
                        except BaseException:
                            pass
                        raise body_exc
            elif has_req_body:
                body_coro = (
                    relay_chunked_body(reader, up_writer)
                    if "chunked" in te
                    else relay_fixed_body(reader, up_writer, cl_int)
                )
                body_task = asyncio.create_task(body_coro)
                done, _ = await asyncio.wait({body_task, resp_head_task}, return_when=asyncio.FIRST_COMPLETED)
                if resp_head_task in done:
                    if not body_task.done():
                        body_task.cancel()
                        try:
                            await body_task
                        except (asyncio.CancelledError, BrokenPipeError, ConnectionResetError, EOFError):
                            pass
                    elif not body_task.cancelled() and body_task.exception() is None:
                        body_complete = True
                    up_head = resp_head_task.result()
                else:
                    body_exc = body_task.exception()
                    if body_exc is None:
                        body_complete = True
                        up_head = await asyncio.wait_for(resp_head_task, timeout=UPSTREAM_TIMEOUT)
                    elif isinstance(body_exc, (BrokenPipeError, ConnectionResetError)):
                        up_head = await asyncio.wait_for(resp_head_task, timeout=10.0)
                    else:
                        resp_head_task.cancel()
                        try:
                            await resp_head_task
                        except BaseException:
                            pass
                        raise body_exc
            else:
                up_head = await asyncio.wait_for(resp_head_task, timeout=UPSTREAM_TIMEOUT)

            # Forward response headers with Connection: close so pooled clients (Node undici/fetch) never hit stale-socket races
            if up_head is None:
                await send_json(writer, 502, "Bad Gateway", {"error": {"message": "Empty response from backend"}})
                if not body_complete:
                    await graceful_early_close(reader, writer)
                return
            resp_line, resp_headers, resp_hdr_map = up_head
            out_resp = [resp_line]
            has_cors = False
            for k, v in resp_headers:
                kl = k.lower()
                if kl in ("connection", "keep-alive"):
                    continue
                if kl == "access-control-allow-origin":
                    has_cors = True
                out_resp.append(f"{k}: {v}")
            if not has_cors:
                out_resp.append("Access-Control-Allow-Origin: *")
            out_resp.append("Connection: close")
            writer.write(("\r\n".join(out_resp) + "\r\n\r\n").encode("iso-8859-1"))
            await writer.drain()

            # Stream upstream response body back to client immediately (zero buffering for SSE).
            resp_te = resp_hdr_map.get("transfer-encoding", "").lower()
            resp_cl_raw = resp_hdr_map.get("content-length")
            resp_cl: int | None = None
            if "chunked" not in resp_te and resp_cl_raw is not None:
                try:
                    resp_cl = max(0, int(resp_cl_raw.strip()))
                except ValueError:
                    resp_cl = None

            if resp_cl is not None:
                rem = resp_cl
                while rem > 0:
                    data = await asyncio.wait_for(up_reader.read(min(CHUNK_SIZE, rem)), timeout=UPSTREAM_TIMEOUT)
                    if not data:
                        break
                    writer.write(data)
                    await writer.drain()
                    rem -= len(data)
            else:
                while True:
                    data = await asyncio.wait_for(up_reader.read(CHUNK_SIZE), timeout=UPSTREAM_TIMEOUT)
                    if not data:
                        break
                    writer.write(data)
                    await writer.drain()

            if not body_complete:
                await graceful_early_close(reader, writer)
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError, EOFError, ProtocolError):
            pass
        except asyncio.TimeoutError:
            try:
                await send_json(writer, 504, "Gateway Timeout", {"error": {"message": "Upstream timeout"}})
            except Exception:
                pass
        except Exception as e:
            print(f"[https-proxy] error: {e}", file=sys.stderr, flush=True)
        finally:
            for t in (body_task, resp_head_task):
                if t is not None and not t.done():
                    t.cancel()
                    try:
                        await t
                    except BaseException:
                        pass
            if up_writer is not None:
                try:
                    up_writer.close()
                    await up_writer.wait_closed()
                except Exception:
                    pass
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


async def run_server(args: argparse.Namespace) -> None:
    valid_keys = load_api_keys(args.api_key_file)
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ssl_ctx.load_cert_chain(certfile=args.cert, keyfile=args.key)

    image_guard = ImageGuard(
        max_images=args.max_images,
        max_pixels=args.max_image_pixels,
        max_tokens=args.max_image_tokens,
        max_dim=args.max_image_dim,
    )
    pixels_file = args.image_pixels_file or str(Path(args.api_key_file).resolve().parent / "image_max_pixels")
    tokens_file = args.image_tokens_file or str(Path(args.api_key_file).resolve().parent / "image_max_tokens")
    proxy = ProxyServer(
        args.upstream_host,
        args.upstream_port,
        valid_keys,
        image_guard=image_guard,
        max_body_bytes=args.max_body_mib * 1024 * 1024,
        image_pixels_file=pixels_file,
        image_tokens_file=tokens_file,
    )
    proxy._sync_image_limits()
    servers = [
        await asyncio.start_server(
            proxy.handle_client,
            host=args.listen_host,
            port=args.listen_port,
            ssl=ssl_ctx,
            limit=1024 * 1024,
            backlog=128,
        )
    ]
    if args.http_port > 0:
        servers.append(
            await asyncio.start_server(
                proxy.handle_client,
                host=args.listen_host,
                port=args.http_port,
                limit=1024 * 1024,
                backlog=128,
            )
        )
    http_note = f" + http://{args.listen_host}:{args.http_port}" if args.http_port > 0 else ""
    print(
        f"[https-proxy] listening on https://{args.listen_host}:{args.listen_port}{http_note} -> "
        f"http://{args.upstream_host}:{args.upstream_port} (keys={len(valid_keys)}, "
        f"image_guard=dim:{image_guard.max_dim}/cnt:{image_guard.max_images}/px:{image_guard.max_pixels}/tok:{image_guard.max_tokens})",
        flush=True,
    )
    stop_evt = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_evt.set)
    try:
        await stop_evt.wait()
    finally:
        for s in servers:
            s.close()
        for s in servers:
            await s.wait_closed()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen-host", default="0.0.0.0")
    ap.add_argument("--listen-port", type=int, default=8443)
    ap.add_argument("--http-port", type=int, default=0, help="Optional LAN HTTP+API-Key port (e.g. 8080; 0=off)")
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=18080)
    ap.add_argument("--cert", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--api-key-file", required=True)
    ap.add_argument("--max-body-mib", type=int, default=int(os.environ.get("MAX_BODY_MIB", "136")))
    ap.add_argument("--max-images", type=int, default=int(os.environ.get("IMAGE_MAX_COUNT", str(DEFAULT_MAX_IMAGES))))
    ap.add_argument("--max-image-pixels", type=int, default=int(os.environ.get("IMAGE_MAX_PIXELS", str(DEFAULT_MAX_IMAGE_PIXELS))))
    ap.add_argument("--max-image-tokens", type=int, default=int(os.environ.get("IMAGE_MAX_TOKENS", str(DEFAULT_MAX_IMAGE_TOKENS))))
    ap.add_argument("--max-image-dim", type=int, default=int(os.environ.get("IMAGE_MAX_DIM", str(DEFAULT_MAX_IMAGE_DIM))))
    ap.add_argument("--image-pixels-file", default=os.environ.get("IMAGE_PIXELS_FILE", ""))
    ap.add_argument("--image-tokens-file", default=os.environ.get("IMAGE_TOKENS_FILE", ""))
    args = ap.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
