#!/usr/bin/env python3
"""strata-esp-inject — lightweight HTTP proxy that injects
`"experimental_speed_projection": true` into generation requests on its own port.

Listens on a dedicated port (default 0.0.0.0:8081) and proxies all traffic to the
upstream Strata server (default 127.0.0.1:8080), appending
`"experimental_speed_projection": true` to JSON bodies on generation endpoints
(`/chat/completions`, `/completions`, `/messages`, `/responses`) when not already set.
All other endpoints pass through unchanged.

Useful when an OpenAI-compatible client cannot send custom top-level JSON body
fields: expose a second model route pointing at this proxy to enable control-vector
speed projection per-route while leaving the default route at zero overhead.
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

INJECT_KEY = "experimental_speed_projection"
# Тело правим только у эндпоинтов генерации.
INJECT_SUFFIXES = ("/chat/completions", "/completions", "/messages", "/responses")
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailer", "trailers", "transfer-encoding", "upgrade", "host"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "strata-esp-inject"

    # --- тело запроса -----------------------------------------------------
    def _read_body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = bytearray()
            while True:
                line = self.rfile.readline(65536).strip()
                if not line:
                    break
                size = int(line.split(b";", 1)[0], 16)
                if size == 0:
                    while True:                       # трейлеры до пустой строки
                        tail = self.rfile.readline(65536)
                        if tail in (b"\r\n", b"\n", b""):
                            break
                    break
                out += self.rfile.read(size)
                self.rfile.read(2)                    # CRLF после чанка
            return bytes(out)
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    def _inject(self, body: bytes, path: str) -> bytes:
        """Дописывает поле в конец объекта, НЕ пересобирая JSON: байты тела до последней `}` не меняются.

        Пересборка через json.dumps меняла длину тела (убирала пробелы), а вместе со старым
        заголовком content-length это давало обрезанный запрос и 400 от Strata (2026-10-09)."""
        if not body or not any(path.endswith(s) for s in INJECT_SUFFIXES):
            return body
        try:
            doc = json.loads(body)
        except ValueError:
            return body
        if not isinstance(doc, dict) or INJECT_KEY in doc:
            return body
        stripped = body.rstrip()
        if not stripped.endswith(b"}"):
            return body
        head = stripped[:-1].rstrip()
        sep = b"" if head.endswith(b"{") else b","
        out = head + sep + b'"' + INJECT_KEY.encode() + b'":true}'
        sys.stderr.write(f"[esp] injected {INJECT_KEY}=true into {path} ({len(body)} -> {len(out)} bytes)\n")
        sys.stderr.flush()
        return out

    # --- ответы -----------------------------------------------------------
    def _json(self, code: int, doc: dict) -> None:
        payload = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _relay(self) -> None:
        host, port = self.server.upstream
        path = urlsplit(self.path).path
        if path == "/__esp__/health":
            return self._json(200, {"status": "ok", "upstream": f"{host}:{port}", "inject": INJECT_KEY})
        try:
            raw = self._read_body()
        except (ValueError, OSError) as e:
            return self._json(400, {"error": {"message": f"strata-esp-inject: bad request body: {e}"}})
        body = self._inject(raw, path)
        # Content-Length пересчитываем сами: клиентский (в любом регистре) обязан быть выброшен,
        # иначе апстрим видит два разных значения и читает первое — тело приходит обрезанным.
        drop = HOP_BY_HOP | {"content-length"}
        headers = {k: v for k, v in self.headers.items() if k.lower() not in drop}
        headers["Host"] = f"{host}:{port}"
        headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(host, port, timeout=None)
        try:
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            conn.close()
            self.log_message("upstream %s:%d unreachable: %s", host, port, e)
            return self._json(502, {"error": {"message": f"strata-esp-inject: upstream {host}:{port} unreachable: {e}"}})
        if resp.status >= 400:                     # диагностика: сохранить тело, на котором споткнулся апстрим
            try:
                with open("/tmp/esp-last-error.json", "wb") as fh:
                    fh.write(body)
                with open("/tmp/esp-last-error.original.json", "wb") as fh:
                    fh.write(raw)
                sys.stderr.write("[esp] upstream %d: dumped forwarded %d B (original %d B, client cl=%s te=%s) "
                                 "to /tmp/esp-last-error.json\n"
                                 % (resp.status, len(body), len(raw),
                                    self.headers.get("Content-Length"), self.headers.get("Transfer-Encoding")))
                sys.stderr.flush()
            except OSError:
                pass
        try:
            self.send_response(resp.status)
            for key, value in resp.getheaders():
                # server/date уже отданы нашим send_response: повторная ретрансляция давала
                # два одинаковых заголовка, и nginx с 2026-11-09 (внешний маршрут /esp)
                # писал в error.log "upstream sent duplicate header line" на каждый запрос.
                if key.lower() in HOP_BY_HOP or key.lower() in ("content-length", "server", "date"):
                    continue
                self.send_header(key, value)
            if self.command == "HEAD" or resp.status in (204, 304):
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            # SSE ретранслируем чанками, без буферизации: read1 отдаёт то, что уже пришло.
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n" % len(chunk))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.log_message("client disconnected mid-response")
        finally:
            conn.close()

    def do_GET(self): self._relay()
    def do_POST(self): self._relay()
    def do_PUT(self): self._relay()
    def do_PATCH(self): self._relay()
    def do_DELETE(self): self._relay()
    def do_OPTIONS(self): self._relay()
    def do_HEAD(self): self._relay()

    def log_message(self, fmt, *args):
        sys.stderr.write("[esp] %s %s\n" % (self.address_string(), fmt % args))
        sys.stderr.flush()


def _pair(spec: str, default_port: int) -> tuple[str, int]:
    host, sep, port = spec.rpartition(":")
    if not sep:
        return spec, default_port
    return host, int(port)


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata ESP injection proxy")
    ap.add_argument("--listen", default="0.0.0.0:8081", help="address:port to listen on")
    ap.add_argument("--upstream", default="127.0.0.1:8080", help="Strata address:port")
    args = ap.parse_args()
    listen, upstream = _pair(args.listen, 8081), _pair(args.upstream, 8080)
    srv = ThreadingHTTPServer(listen, Handler)
    srv.daemon_threads = True
    srv.upstream = upstream
    print(f"[esp] listening on {listen[0]}:{listen[1]} -> {upstream[0]}:{upstream[1]}; "
          f"injecting {INJECT_KEY}=true on {', '.join(INJECT_SUFFIXES)}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
