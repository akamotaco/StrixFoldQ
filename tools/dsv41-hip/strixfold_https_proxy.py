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
import signal
import socket
import ssl
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent.parent / "relay"):
    if (_cand / "protocol.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from protocol import (  # noqa: E402
    ProtocolError,
    graceful_early_close,
    open_upstream_connection as open_upstream,
    race_body_and_response_head,
    read_http_head,
    strip_hop_headers,
)

CHUNK_SIZE = 262144
UPSTREAM_TIMEOUT = 1800.0  # allow long 524K prefill waits


def _set_nodelay(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass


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


async def send_json(writer: asyncio.StreamWriter, status: int, reason: str, payload: dict, head_only: bool = False) -> None:
    body = json.dumps(payload).encode("utf-8")
    resp = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Access-Control-Allow-Origin: *\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(resp if head_only else resp + body)
    await writer.drain()


async def relay_chunked_body(reader: asyncio.StreamReader, up_writer: asyncio.StreamWriter) -> None:
    while True:
        size_line = await reader.readline()
        if not size_line:
            raise EOFError("Premature EOF in chunked request body")
        if up_writer.is_closing():
            raise BrokenPipeError("Upstream closed during chunked body")
        up_writer.write(size_line)
        chunk_hex = size_line.split(b";", 1)[0].strip()
        if not chunk_hex or chunk_hex.startswith((b"-", b"+")):
            raise ProtocolError(f"Invalid chunk size: {chunk_hex!r}")
        try:
            chunk_len = int(chunk_hex, 16)
        except ValueError as exc:
            raise ProtocolError(f"Invalid chunk size: {chunk_hex!r}") from exc
        if chunk_len == 0:
            trailer_bytes = 0
            while True:
                trailer = await reader.readline()
                if not trailer:
                    raise EOFError("Premature EOF in chunked trailers")
                trailer_bytes += len(trailer)
                if trailer_bytes > 65536:
                    raise ProtocolError("Chunked request trailers exceed 64 KiB limit")
                if up_writer.is_closing():
                    raise BrokenPipeError("Upstream closed during chunked trailer")
                up_writer.write(trailer)
                if trailer in (b"\r\n", b"\n"):
                    break
            await up_writer.drain()
            break
        rem = chunk_len + 2  # payload + CRLF
        pending = 0
        while rem > 0:
            data = await reader.read(min(CHUNK_SIZE, rem))
            if not data:
                raise EOFError("Truncated chunked request body")
            if up_writer.is_closing():
                raise BrokenPipeError("Upstream closed during chunked body")
            up_writer.write(data)
            rem -= len(data)
            pending += len(data)
            if pending >= 256 * 1024:
                await up_writer.drain()
                pending = 0
        if pending > 0:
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
    def __init__(self, upstream_host: str, upstream_port: int, valid_keys: list[str]):
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.valid_keys = valid_keys

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        _set_nodelay(writer)
        up_writer: asyncio.StreamWriter | None = None
        sent_headers = False
        try:
            try:
                head = await asyncio.wait_for(read_http_head(reader), timeout=30.0)
            except asyncio.TimeoutError:
                return
            if head is None:
                return
            req_line, raw_headers, hdr_map = head
            parts = req_line.split(" ", 2)
            if len(parts) < 3:
                await send_json(writer, 400, "Bad Request", {"error": {"message": "Malformed HTTP request line"}})
                return
            method, target, _version = parts
            path_only = target.split("?", 1)[0]

            te = hdr_map.get("transfer-encoding", "").lower()
            cl_raw = hdr_map.get("content-length")
            cl_int = 0
            if cl_raw is not None:
                if "chunked" in te:
                    await send_json(writer, 400, "Bad Request", {"error": {"message": "Both Transfer-Encoding and Content-Length present"}})
                    return
                try:
                    cl_int = int(cl_raw.strip())
                except ValueError:
                    await send_json(writer, 400, "Bad Request", {"error": {"message": "Invalid Content-Length header"}})
                    return
                if cl_int < 0:
                    await send_json(writer, 400, "Bad Request", {"error": {"message": "Negative Content-Length header"}})
                    return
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
            if path_only == "/health" and method in ("GET", "HEAD"):
                head_only = method == "HEAD"
                is_tls = writer.get_extra_info("ssl_object") is not None
                uw: asyncio.StreamWriter | None = None
                try:
                    ur, uw = await asyncio.wait_for(
                        asyncio.open_connection(self.upstream_host, self.upstream_port), timeout=3.0
                    )
                    uw.write(f"GET /health HTTP/1.1\r\nHost: {self.upstream_host}:{self.upstream_port}\r\nConnection: close\r\n\r\n".encode("ascii"))
                    await uw.drain()
                    status_line = await asyncio.wait_for(ur.readline(), timeout=3.0)
                    if b" 200 " in status_line:
                        await send_json(writer, 200, "OK", {"status": "ok", "tls": is_tls}, head_only=head_only)
                    else:
                        await send_json(writer, 503, "Service Unavailable", {"status": "backend_not_ready", "tls": is_tls}, head_only=head_only)
                except Exception:
                    await send_json(writer, 503, "Service Unavailable", {"status": "backend_offline", "tls": is_tls}, head_only=head_only)
                finally:
                    if uw is not None:
                        try:
                            uw.close()
                            await uw.wait_closed()
                        except Exception:
                            pass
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
                _set_nodelay(up_writer)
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

            # Forward request head (strip hop-by-hop, expect, & auth headers so backend sees clean local request)
            out_lines = [f"{method} {target} HTTP/1.1", f"Host: {self.upstream_host}:{self.upstream_port}"]
            for k, v in strip_hop_headers(raw_headers):
                kl = k.lower()
                if kl in ("authorization", "x-api-key", "expect"):
                    continue
                out_lines.append(f"{k}: {v}")
            if "chunked" in te:
                out_lines.append("Transfer-Encoding: chunked")
            out_lines.append("Connection: close")
            up_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("iso-8859-1"))
            await up_writer.drain()

            # Satisfy client Expect: 100-continue locally after auth & upstream connect succeed
            if has_req_body and hdr_map.get("expect", "").lower() == "100-continue":
                writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                await writer.drain()

            # Read upstream response head concurrently with body upload so early rejections
            # (e.g. 400 body/image limit / 429 queue full) stop body writes immediately and deliver
            # the backend's exact HTTP JSON error to the client without TCP RST data loss.
            body_coro = None
            if has_req_body:
                body_coro = (
                    relay_chunked_body(reader, up_writer)
                    if "chunked" in te
                    else relay_fixed_body(reader, up_writer, cl_int)
                )
            up_head, body_complete = await race_body_and_response_head(
                up_reader, up_writer, body_coro, timeout_s=UPSTREAM_TIMEOUT
            )

            # Forward response headers with Connection: close so pooled clients (Node undici/fetch) never hit stale-socket races
            if up_head is None:
                await send_json(writer, 502, "Bad Gateway", {"error": {"message": "Empty response from backend"}})
                if not body_complete:
                    await graceful_early_close(reader, writer)
                return
            resp_line, resp_headers, resp_hdr_map = up_head
            out_resp = [resp_line]
            has_cors = False
            for k, v in strip_hop_headers(resp_headers):
                kl = k.lower()
                if kl == "access-control-allow-origin":
                    has_cors = True
                out_resp.append(f"{k}: {v}")
            if "chunked" in resp_hdr_map.get("transfer-encoding", "").lower():
                out_resp.append("Transfer-Encoding: chunked")
            if not has_cors:
                out_resp.append("Access-Control-Allow-Origin: *")
            out_resp.append("Connection: close")
            sent_headers = True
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

            # Stream upstream response body back to client immediately (zero buffering for SSE),
            # watching client EOF so aborted SSE/long-prefill requests immediately close upstream.
            async def _watch_client_eof() -> None:
                try:
                    while True:
                        chunk = await reader.read(1)
                        if not chunk:
                            return
                except Exception:
                    return

            async def _read_up(nbytes: int) -> bytes:
                read_task = asyncio.create_task(up_reader.read(nbytes))
                if not body_complete or eof_task is None:
                    try:
                        return await asyncio.wait_for(read_task, timeout=UPSTREAM_TIMEOUT)
                    except BaseException:
                        read_task.cancel()
                        raise
                done, _ = await asyncio.wait({read_task, eof_task}, timeout=UPSTREAM_TIMEOUT, return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    read_task.cancel()
                    raise asyncio.TimeoutError()
                if eof_task in done and read_task not in done:
                    read_task.cancel()
                    raise ConnectionResetError("Client closed connection during upstream stream")
                return await read_task

            eof_task: asyncio.Task[None] | None = asyncio.create_task(_watch_client_eof()) if body_complete else None
            try:
                if resp_cl is not None:
                    rem = resp_cl
                    while rem > 0:
                        data = await _read_up(min(CHUNK_SIZE, rem))
                        if not data:
                            break
                        writer.write(data)
                        await asyncio.wait_for(writer.drain(), timeout=60.0)
                        rem -= len(data)
                else:
                    while True:
                        data = await _read_up(CHUNK_SIZE)
                        if not data:
                            break
                        writer.write(data)
                        await asyncio.wait_for(writer.drain(), timeout=60.0)
            finally:
                if eof_task is not None and not eof_task.done():
                    eof_task.cancel()
                    try:
                        await eof_task
                    except BaseException:
                        pass

            if not body_complete:
                await graceful_early_close(reader, writer)
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError, EOFError, ProtocolError):
            pass
        except asyncio.TimeoutError:
            if not sent_headers:
                try:
                    await send_json(writer, 504, "Gateway Timeout", {"error": {"message": "Upstream timeout"}})
                except Exception:
                    pass
        except Exception as e:
            print(f"[https-proxy] error: {e}", file=sys.stderr, flush=True)
        finally:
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

    proxy = ProxyServer(args.upstream_host, args.upstream_port, valid_keys)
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
        f"http://{args.upstream_host}:{args.upstream_port} (keys={len(valid_keys)})",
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
    args = ap.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
