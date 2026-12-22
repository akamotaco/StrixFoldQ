#!/usr/bin/env python3
"""Outbound WSS/WS reverse-tunnel client for StrixFold (used when relay runs on an external VPS).

Not required when the relay server is on the same intranet as StrixFold (use UPSTREAM_URL=http://... instead).
Zero external dependencies (Python 3.10+ standard library only).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import signal
import ssl
import time
from pathlib import Path
from urllib.parse import urlsplit

from protocol import (
    MSG_CANCEL,
    MSG_REQ_BODY,
    MSG_REQ_END,
    MSG_REQ_START,
    MSG_RESP_BODY,
    MSG_RESP_END,
    MSG_RESP_START,
    MSG_STREAM_ERR,
    OP_BINARY,
    OP_CLOSE,
    OP_PING,
    OP_PONG,
    ProtocolError,
    encode_http_chunk,
    iter_http_body,
    load_dotenv,
    open_upstream_connection,
    pack_tunnel_msg,
    read_http_head,
    read_http_response_head,
    strip_hop_headers,
    unpack_tunnel_msg,
    ws_accept_key,
    ws_read_message,
    ws_send,
)

HERE = Path(__file__).resolve().parent
PING_INTERVAL_S = 15.0
PONG_TIMEOUT_S = 45.0
UPSTREAM_TIMEOUT_S = 1800.0

log = logging.getLogger("strixfold.tunnel")


class TunnelClient:
    """Maintains an outbound encrypted WebSocket tunnel to relay_server.py."""

    def __init__(
        self,
        relay_ws_url: str,
        tunnel_secret: str,
        local_upstream: str,
        *,
        local_api_key: str = "",
        insecure_tls: bool = False,
    ) -> None:
        self.relay_ws_url = relay_ws_url.strip()
        self.tunnel_secret = tunnel_secret.strip()
        self.local_upstream = local_upstream.strip()
        self.local_api_key = local_api_key.strip()
        self.insecure_tls = insecure_tls

        rp = urlsplit(self.relay_ws_url)
        if rp.scheme not in ("ws", "wss") or not rp.hostname:
            raise ValueError(f"Invalid RELAY_WS_URL: {relay_ws_url!r} (expected ws:// or wss://)")
        self._r_scheme = rp.scheme
        self._r_host = rp.hostname
        self._r_port = rp.port or (443 if rp.scheme == "wss" else 80)
        self._r_path = rp.path or "/_tunnel"
        if rp.query:
            self._r_path += "?" + rp.query

        lp = urlsplit(self.local_upstream)
        if lp.scheme not in ("http", "https") or not lp.hostname:
            raise ValueError(f"Invalid LOCAL_UPSTREAM: {local_upstream!r}")
        self._l_scheme = lp.scheme
        self._l_host = lp.hostname
        self._l_port = lp.port or (443 if lp.scheme == "https" else 80)
        self._l_prefix = lp.path.rstrip("/")

        self._stop = asyncio.Event()
        self._cached_relay_ssl: ssl.SSLContext | None = None
        if self._r_scheme == "wss":
            ctx = ssl.create_default_context()
            if self.insecure_tls:
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            self._cached_relay_ssl = ctx
        self._cached_local_ssl: ssl.SSLContext | None = None
        if self._l_scheme == "https":
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            self._cached_local_ssl = ctx

    def stop(self) -> None:
        self._stop.set()

    def _relay_ssl_ctx(self) -> ssl.SSLContext | None:
        return self._cached_relay_ssl

    def _local_ssl_ctx(self) -> ssl.SSLContext | None:
        return self._cached_local_ssl

    async def _connect_once(self) -> None:
        ssl_ctx = self._relay_ssl_ctx()
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                self._r_host,
                self._r_port,
                ssl=ssl_ctx,
                server_hostname=self._r_host if ssl_ctx else None,
                limit=1024 * 1024,
            ),
            timeout=15.0,
        )
        send_lock = asyncio.Lock()
        active_tasks: dict[int, asyncio.Task[None]] = {}
        req_queues: dict[int, asyncio.Queue[bytes | None]] = {}
        last_rx = time.monotonic()

        try:
            sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
            host_hdr = f"{self._r_host}:{self._r_port}" if self._r_port not in (80, 443) else self._r_host
            handshake = (
                f"GET {self._r_path} HTTP/1.1\r\n"
                f"Host: {host_hdr}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {sec_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                f"X-Tunnel-Token: {self.tunnel_secret}\r\n\r\n"
            ).encode("ascii")
            writer.write(handshake)
            await writer.drain()

            head = await asyncio.wait_for(read_http_head(reader), timeout=15.0)
            if head is None:
                raise ConnectionError("Relay closed connection during handshake")
            status_line, _raw, hdr_map = head
            if " 101 " not in status_line:
                raise ConnectionError(f"Relay rejected tunnel handshake: {status_line}")
            if hdr_map.get("sec-websocket-accept", "") != ws_accept_key(sec_key):
                raise ProtocolError("Invalid Sec-WebSocket-Accept from relay")

            log.info("Tunnel connected to %s -> forwarding to %s", self.relay_ws_url, self.local_upstream)

            async def send_tunnel(mtype: int, sid: int, payload: bytes = b"") -> None:
                await ws_send(writer, send_lock, OP_BINARY, pack_tunnel_msg(mtype, sid, payload), mask=True)

            async def handle_stream(sid: int, meta: dict, body_q: asyncio.Queue[bytes | None]) -> None:
                method = str(meta.get("method", "GET"))
                path = str(meta.get("path", "/"))
                headers = [(str(k), str(v)) for k, v in meta.get("headers", [])]
                headers = strip_hop_headers(headers)
                if self.local_api_key:
                    headers = [(k, v) for k, v in headers if k.lower() not in ("authorization", "x-api-key")]
                    headers.append(("Authorization", f"Bearer {self.local_api_key}"))
                    if path.startswith("/v1/messages"):
                        headers.append(("x-api-key", self.local_api_key))

                try:
                    up_r, up_w = await asyncio.wait_for(
                        open_upstream_connection(self._l_host, self._l_port, ssl_ctx=self._local_ssl_ctx()),
                        timeout=10.0,
                    )
                except Exception as exc:
                    await send_tunnel(MSG_STREAM_ERR, sid, f"local upstream unreachable: {exc}".encode("utf-8"))
                    return

                body_task: asyncio.Task | None = None
                resp_head_task: asyncio.Task | None = None
                try:
                    # Peek first body item so GET/empty requests avoid chunked header
                    first = await body_q.get()
                    has_body = first is not None
                    full_path = f"{self._l_prefix}{path}"
                    req_lines = [f"{method} {full_path} HTTP/1.1\r\n", f"Host: {self._l_host}:{self._l_port}\r\n"]
                    for k, v in headers:
                        if k.lower() in ("content-length", "expect"):
                            continue
                        req_lines.append(f"{k}: {v}\r\n")
                    if has_body:
                        req_lines.append("Transfer-Encoding: chunked\r\n")
                    req_lines.append("Connection: close\r\n\r\n")
                    up_w.write("".join(req_lines).encode("iso-8859-1"))
                    await up_w.drain()

                    resp_head_task = asyncio.create_task(read_http_response_head(up_r))
                    body_complete = not has_body

                    if has_body:
                        async def _pump_req_body() -> None:
                            assert first is not None
                            if first:
                                up_w.write(encode_http_chunk(first))
                                await up_w.drain()
                            while True:
                                ch = await body_q.get()
                                if ch is None:
                                    break
                                if ch:
                                    up_w.write(encode_http_chunk(ch))
                                    await up_w.drain()
                            up_w.write(b"0\r\n\r\n")
                            await up_w.drain()

                        body_task = asyncio.create_task(_pump_req_body())
                        done, _ = await asyncio.wait({body_task, resp_head_task}, return_when=asyncio.FIRST_COMPLETED)
                        if resp_head_task in done:
                            if not body_task.done():
                                body_task.cancel()
                                try:
                                    await body_task
                                except (asyncio.CancelledError, BrokenPipeError, ConnectionResetError):
                                    pass
                            elif not body_task.cancelled() and body_task.exception() is None:
                                body_complete = True
                            rhead = resp_head_task.result()
                        else:
                            b_exc = body_task.exception()
                            if b_exc is None:
                                body_complete = True
                                rhead = await asyncio.wait_for(resp_head_task, timeout=UPSTREAM_TIMEOUT_S)
                            elif isinstance(b_exc, (BrokenPipeError, ConnectionResetError)):
                                rhead = await asyncio.wait_for(resp_head_task, timeout=10.0)
                            else:
                                resp_head_task.cancel()
                                try:
                                    await resp_head_task
                                except BaseException:
                                    pass
                                raise b_exc
                    else:
                        rhead = await asyncio.wait_for(resp_head_task, timeout=UPSTREAM_TIMEOUT_S)

                    if rhead is None:
                        await send_tunnel(MSG_STREAM_ERR, sid, b"empty upstream response")
                        return
                    if body_complete and hasattr(up_w.transport, "get_protocol"):
                        proto = up_w.transport.get_protocol()
                        if hasattr(proto, "allow_reset"):
                            proto.allow_reset = False
                    rstatus, rheaders, rmap = rhead
                    sp = rstatus.split(" ", 2)
                    code = int(sp[1]) if len(sp) >= 2 and sp[1].isdigit() else 502
                    reason = sp[2] if len(sp) >= 3 else ""
                    rmeta = json.dumps({
                        "status": code,
                        "reason": reason,
                        "headers": strip_hop_headers(rheaders),
                    }).encode("utf-8")
                    await send_tunnel(MSG_RESP_START, sid, rmeta)

                    read_eof = ("chunked" not in rmap.get("transfer-encoding", "").lower()) and ("content-length" not in rmap)
                    async for chunk in iter_http_body(up_r, rmap, max_bytes=0, read_until_eof=read_eof):
                        await send_tunnel(MSG_RESP_BODY, sid, chunk)
                    await send_tunnel(MSG_RESP_END, sid)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    log.warning("Stream %d error (%s %s): %s", sid, method, path, exc)
                    try:
                        await send_tunnel(MSG_STREAM_ERR, sid, str(exc).encode("utf-8"))
                    except Exception:
                        pass
                finally:
                    for t in (body_task, resp_head_task):
                        if t is not None and not t.done():
                            t.cancel()
                            try:
                                await t
                            except BaseException:
                                pass
                    req_queues.pop(sid, None)
                    active_tasks.pop(sid, None)
                    try:
                        up_w.close()
                        await up_w.wait_closed()
                    except Exception:
                        pass

            async def ping_loop() -> None:
                try:
                    while not self._stop.is_set():
                        await asyncio.sleep(PING_INTERVAL_S)
                        if time.monotonic() - last_rx > PONG_TIMEOUT_S:
                            log.warning("Relay heartbeat timed out (>%.0fs); closing tunnel to reconnect", PONG_TIMEOUT_S)
                            writer.close()
                            return
                        await ws_send(writer, send_lock, OP_PING, b"ping", mask=True)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    log.warning("Tunnel ping failed (%s); closing tunnel to reconnect", exc)
                    try:
                        writer.close()
                    except Exception:
                        pass

            async def _on_ctrl(op: int, pl: bytes) -> None:
                nonlocal last_rx
                last_rx = time.monotonic()
                if op == OP_PING:
                    await ws_send(writer, send_lock, OP_PONG, pl, mask=True)

            ping_task = asyncio.create_task(ping_loop())
            stop_task = asyncio.create_task(self._stop.wait())
            try:
                while not self._stop.is_set():
                    read_task = asyncio.create_task(ws_read_message(reader, expect_masked=False, on_control=_on_ctrl))
                    done, _ = await asyncio.wait({read_task, stop_task, ping_task}, return_when=asyncio.FIRST_COMPLETED)
                    if read_task not in done:
                        read_task.cancel()
                        try:
                            await read_task
                        except BaseException:
                            pass
                        break
                    msg = read_task.result()
                    if msg is None:
                        break
                    last_rx = time.monotonic()
                    opcode, payload = msg
                    if opcode == OP_PING:
                        await ws_send(writer, send_lock, OP_PONG, payload, mask=True)
                    elif opcode == OP_PONG:
                        continue
                    elif opcode == OP_CLOSE:
                        break
                    elif opcode == OP_BINARY:
                        mtype, sid, data = unpack_tunnel_msg(payload)
                        if mtype == MSG_REQ_START:
                            meta = json.loads(data.decode("utf-8"))
                            q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=1024)
                            req_queues[sid] = q
                            active_tasks[sid] = asyncio.create_task(handle_stream(sid, meta, q))
                        elif mtype == MSG_REQ_BODY:
                            q = req_queues.get(sid)
                            if q is not None:
                                try:
                                    q.put_nowait(data)
                                except asyncio.QueueFull:
                                    log.warning("Tunnel stream %d upload queue full; cancelling stream", sid)
                                    req_queues.pop(sid, None)
                                    t = active_tasks.pop(sid, None)
                                    if t is not None:
                                        t.cancel()
                                    await send_tunnel(MSG_STREAM_ERR, sid, b"local upstream backpressure timeout")
                        elif mtype == MSG_REQ_END:
                            q = req_queues.get(sid)
                            if q is not None:
                                try:
                                    q.put_nowait(None)
                                except asyncio.QueueFull:
                                    try:
                                        q.get_nowait()
                                    except asyncio.QueueEmpty:
                                        pass
                                    q.put_nowait(None)
                        elif mtype == MSG_CANCEL:
                            t = active_tasks.pop(sid, None)
                            req_queues.pop(sid, None)
                            if t is not None:
                                t.cancel()
            finally:
                stop_task.cancel()
                ping_task.cancel()
                for t in list(active_tasks.values()):
                    t.cancel()
                if active_tasks:
                    await asyncio.gather(*active_tasks.values(), return_exceptions=True)
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def run_forever(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                await self._connect_once()
                if self._stop.is_set():
                    break
                log.warning("Tunnel disconnected cleanly; reconnecting...")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("Tunnel error: %s", exc)
            if time.monotonic() - started > 30.0:
                backoff = 1.0
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2.0, 15.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="StrixFold Outbound Reverse-Tunnel Client (for home node0)")
    parser.add_argument("--env", default=str(HERE / ".env"), help="Path to .env file")
    parser.add_argument("--relay", default=None, help="Relay WebSocket URL (e.g. wss://ai.example.com:8443/_tunnel)")
    parser.add_argument("--secret", default=None, help="Shared TUNNEL_SECRET")
    parser.add_argument("--local", default=None, help="Local StrixFold URL (default: http://127.0.0.1:18080)")
    parser.add_argument("--local-api-key", default=None, help="Optional Bearer key for local proxy")
    parser.add_argument("--insecure", action="store_true", help="Skip TLS verification (testing only)")
    parser.add_argument("--log-level", default=os.environ.get("LOG_LEVEL", "INFO"))
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_dotenv(args.env)

    relay_url = args.relay or os.environ.get("RELAY_WS_URL", "").strip()
    secret = args.secret or os.environ.get("TUNNEL_SECRET", "").strip()
    local_url = args.local or os.environ.get("LOCAL_UPSTREAM", "http://127.0.0.1:18080").strip()
    local_key = args.local_api_key if args.local_api_key is not None else os.environ.get("LOCAL_API_KEY", "").strip()
    insecure = args.insecure or os.environ.get("RELAY_INSECURE_TLS", "0").strip() in ("1", "true", "yes")

    if not relay_url or not secret:
        parser.error("RELAY_WS_URL and TUNNEL_SECRET must be provided via CLI flags or .env")

    client = TunnelClient(relay_url, secret, local_url, local_api_key=local_key, insecure_tls=insecure)

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, client.stop)
            except (NotImplementedError, RuntimeError):
                pass
        await client.run_forever()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        log.info("Tunnel client stopped.")


if __name__ == "__main__":
    main()
