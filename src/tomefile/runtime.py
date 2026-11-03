from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import httpx

from tomefile.errors import TomeError, UpstreamError


def find_llama_server() -> str:
    found = shutil.which("llama-server")
    if found:
        return found
    beside = Path(sys.argv[0]).resolve().parent / "llama-server"  # next to the tomefile binary
    if beside.is_file():
        return str(beside)
    raise TomeError("llama-server is not on PATH")


def choose_port(requested: int | None) -> int:
    preferred = 8080 if requested is None else requested
    if _can_bind(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LlamaServer:

    def __init__(
        self,
        model: Path,
        *,
        embeddings: bool,
        ngl: int | None = None,
        threads: int | None = None,
    ) -> None:
        self.model = model
        self.embeddings = embeddings
        self.ngl = ngl
        self.threads = threads
        self.port = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._log: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.port = _ephemeral_port()
        binary = find_llama_server()
        command = [
            binary,
            "-m",
            str(self.model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        if self.embeddings:
            command.extend(["--embeddings", "-c", "2048"])
        else:
            if self.ngl is not None:
                command.extend(["-ngl", str(self.ngl)])
            if self.threads is not None:
                command.extend(["-t", str(self.threads)])
        handle = tempfile.NamedTemporaryFile(prefix="tomefile-llama-", suffix=".log", delete=False)
        self._log = Path(handle.name)
        self._process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
        handle.close()
        try:
            _wait_healthy(self.base_url, self._process, self._log)
        except Exception:
            self.stop()
            raise
        kind = "embed" if self.embeddings else "chat"
        print(f"{kind} worker {self.base_url}", file=sys.stderr)

    def stop(self) -> None:
        process = self._process
        self._process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if self._log is not None:
            self._log.unlink(missing_ok=True)
            self._log = None

    def embed(self, text: str) -> list[float]:
        return embed_query(self.base_url, text)


def embed_query(base_url: str, text: str) -> list[float]:
    try:
        response = httpx.post(
            f"{base_url}/v1/embeddings",
            json={"input": text},
            timeout=120,
        )
    except httpx.HTTPError as exc:
        raise UpstreamError(f"embedder is unavailable: {exc}") from exc
    if response.status_code >= 400:
        raise UpstreamError(f"embedder rejected the query: {response.text}")
    try:
        vector = response.json()["data"][0]["embedding"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise UpstreamError("embedder returned an unexpected response") from exc
    return [float(value) for value in vector]


def check_ollama() -> None:
    try:
        response = httpx.get("http://127.0.0.1:11434/v1/models", timeout=5)
    except httpx.HTTPError as exc:
        raise TomeError(f"Ollama is not answering on 127.0.0.1:11434: {exc}") from exc
    if response.status_code >= 400:
        raise TomeError(f"Ollama is not answering on 127.0.0.1:11434: HTTP {response.status_code}")


class HttpUpstream:
    def __init__(self, url: str, model: str) -> None:
        self.url = url
        self.model = model

    def complete(self, messages: list[dict[str, str]], temperature: float | None) -> str:
        try:
            response = httpx.post(self.url, json=self._payload(messages, temperature, False), timeout=None)
        except httpx.HTTPError as exc:
            raise UpstreamError(f"chat backend is unavailable: {exc}") from exc
        if response.status_code >= 400:
            raise UpstreamError(response.text)
        try:
            return str(response.json()["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise UpstreamError("chat backend returned an unexpected response") from exc

    def stream(self, messages: list[dict[str, str]], temperature: float | None) -> Iterator[str]:
        try:
            with httpx.stream(
                "POST",
                self.url,
                json=self._payload(messages, temperature, True),
                timeout=None,
            ) as response:
                if response.status_code >= 400:
                    raise UpstreamError(response.read().decode("utf-8", errors="replace"))
                for line in response.iter_lines():
                    token = _token_from_sse(line)
                    if token:
                        yield token
        except UpstreamError:
            raise
        except httpx.HTTPError as exc:
            raise UpstreamError(f"chat backend is unavailable: {exc}") from exc

    def _payload(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        stream: bool,
    ) -> dict[str, object]:
        body: dict[str, object] = {"model": self.model, "messages": messages, "stream": stream}
        if temperature is not None:
            body["temperature"] = temperature
        return body


def _token_from_sse(line: str) -> str | None:
    if not line.startswith("data:"):
        return None
    data = line[len("data:") :].strip()
    if data == "" or data == "[DONE]":
        return None
    try:
        body = json.loads(data)
        delta = body["choices"][0].get("delta") or {}
        content = delta.get("content")
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if not isinstance(content, str) or content == "":
        return None
    return content


def _ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _can_bind(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _wait_healthy(base_url: str, process: subprocess.Popen[bytes], log_path: Path) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise TomeError(f"llama-server exited\n{_tail(log_path)}")
        try:
            response = httpx.get(f"{base_url}/health", timeout=1)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.2)
    raise TomeError(f"llama-server health check timed out\n{_tail(log_path)}")


def _tail(path: Path) -> str:
    try:
        data = path.read_bytes()[-4000:]
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")
