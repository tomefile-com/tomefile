from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tomefile.runtime import LlamaServer, embed_query


class _EmbedHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        body = json.dumps({"data": [{"embedding": [0.25, 0.5]}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


def test_embed_query_ignores_proxy_env_with_ipv6_no_proxy(monkeypatch) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EmbedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,[::1]")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
        monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,[::1]")
        host, port = server.server_address[:2]
        vector = embed_query(f"http://{host}:{port}", "leave policy")
        assert vector == [0.25, 0.5]
    finally:
        server.shutdown()
        server.server_close()


class _DeadProcess:
    def __init__(self) -> None:
        self.waited = False

    def poll(self) -> int:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return 0

    def terminate(self) -> None:
        raise AssertionError("dead worker should be reaped, not terminated")

    def kill(self) -> None:
        raise AssertionError("dead worker should be reaped, not killed")


def test_llama_server_stop_reaps_a_dead_worker(tmp_path: Path) -> None:
    server = LlamaServer(tmp_path / "model.gguf", embeddings=False)
    process = _DeadProcess()
    log = tmp_path / "worker.log"
    log.write_text("gone", encoding="utf-8")
    server._process = process  # type: ignore[assignment]
    server._log = log
    server.stop()
    assert process.waited
    assert server._process is None
    assert not log.exists()
