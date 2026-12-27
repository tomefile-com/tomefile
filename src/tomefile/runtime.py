from __future__ import annotations

import ctypes
import json
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx

from tomefile.errors import UpstreamError, tome_error, upstream_error
from tomefile.llama import find_llama, llama_env


def find_llama_server() -> list[str]:
    return find_llama()


def choose_port(requested: int | None, default: int = 8080) -> int:
    preferred = default if requested is None else requested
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
        rerank: bool = False,
        ctx_size: int | None = None,
    ) -> None:
        self.model = model
        self.embeddings = embeddings
        self.rerank = rerank
        self.ngl = ngl
        self.threads = threads
        self.ctx_size = ctx_size
        self.port = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._log: Path | None = None
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.port = _ephemeral_port()
        command = [
            *find_llama_server(),
            "-m",
            str(self.model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        if self.embeddings:
            command.extend(["--embeddings", "-c", "2048"])
        elif self.rerank:
            command.extend(["--reranking", "-c", "2048"])
        elif self.ctx_size is not None:
            command.extend(["-c", str(self.ctx_size)])
        if self.ngl is not None:
            command.extend(["-ngl", str(self.ngl)])
        if self.threads is not None:
            command.extend(["-t", str(self.threads)])
        handle = tempfile.NamedTemporaryFile(prefix="tomefile-llama-", suffix=".log", delete=False)
        self._log = Path(handle.name)
        self._process = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=llama_env(command),
            preexec_fn=_die_with_parent if sys.platform.startswith("linux") else None,
        )
        handle.close()
        try:
            _wait_healthy(self.base_url, self._process, self._log)
        except Exception:
            self.stop()
            raise
        kind = "embed" if self.embeddings else "rerank" if self.rerank else "chat"
        from tomefile.term import worker

        worker(kind, self.base_url)

    def stop(self) -> None:
        process = self._process
        self._process = None
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            else:
                process.wait(timeout=1)
        if self._log is not None:
            self._log.unlink(missing_ok=True)
            self._log = None

    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def ensure(self) -> None:
        with self._lock:
            if self.alive():
                return
            self.stop()
            self.start()

    def embed(self, text: str) -> list[float]:
        self.ensure()
        return embed_query(self.base_url, text)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        self.ensure()
        return embed_batch(self.base_url, texts)

    def rerank_documents(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float | None]]:
        self.ensure()
        return rerank_query(self.base_url, query, documents, top_n)


def embed_query(base_url: str, text: str) -> list[float]:
    try:
        response = httpx.post(
            f"{base_url}/v1/embeddings",
            json={"input": text},
            timeout=120,
            trust_env=False,
        )
    except httpx.HTTPError as exc:
        raise upstream_error(
            "embed text",
            f"embedder is unavailable: {exc}",
            "the local embedding worker to answer on 127.0.0.1",
            "queries and chunks cannot be embedded without that worker",
        ) from exc
    if response.status_code >= 400:
        raise upstream_error(
            "embed text",
            f"embedder rejected the query: {response.text}",
            "the embedding worker to accept the text and return a vector",
            "a rejected embed request stops retrieval",
        )
    try:
        vector = response.json()["data"][0]["embedding"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise upstream_error(
            "embed text",
            "embedder returned an unexpected response",
            "JSON with data[0].embedding as a list of numbers",
            "the vector cannot be read from that response",
        ) from exc
    return [float(value) for value in vector]


def embed_batch(base_url: str, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if len(texts) == 1:
        return [embed_query(base_url, texts[0])]
    try:
        response = httpx.post(
            f"{base_url}/v1/embeddings",
            json={"input": texts},
            timeout=300,
            trust_env=False,
        )
    except httpx.HTTPError as exc:
        raise upstream_error(
            "embed text",
            f"embedder is unavailable: {exc}",
            "the local embedding worker to answer on 127.0.0.1",
            "queries and chunks cannot be embedded without that worker",
        ) from exc
    if response.status_code >= 400:
        raise upstream_error(
            "embed text",
            f"embedder rejected the batch: {response.text}",
            "the embedding worker to accept a list of texts and return one vector each",
            "a rejected embed batch stops indexing",
        )
    try:
        rows = response.json()["data"]
        ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
        vectors = [[float(value) for value in row["embedding"]] for row in ordered]
    except (KeyError, TypeError, ValueError) as exc:
        raise upstream_error(
            "embed text",
            "embedder returned an unexpected batch response",
            "JSON with data[].embedding as a list of numbers",
            "the vectors cannot be read from that response",
        ) from exc
    if len(vectors) != len(texts):
        raise upstream_error(
            "embed text",
            "embedder returned a different number of vectors than texts",
            "one embedding for every input text",
            "a mismatched batch would store the wrong vectors",
        )
    return vectors


def rerank_query(base_url: str, query: str, documents: list[str], top_n: int) -> list[tuple[int, float | None]]:
    if not documents:
        return []
    try:
        response = httpx.post(
            f"{base_url}/v1/rerank",
            json={"query": query, "documents": documents, "top_n": top_n},
            timeout=120,
            trust_env=False,
        )
    except httpx.HTTPError as exc:
        raise upstream_error(
            "rerank chunks",
            f"reranker is unavailable: {exc}",
            "the local rerank worker to answer on 127.0.0.1",
            "candidate chunks cannot be reordered without that worker",
        ) from exc
    if response.status_code >= 400:
        raise upstream_error(
            "rerank chunks",
            f"reranker rejected the query: {response.text}",
            "the rerank worker to accept the query and documents",
            "a rejected rerank request stops retrieval",
        )
    try:
        body = response.json()
        rows = body["results"] if isinstance(body, dict) else body
        order = [_rerank_hit(row) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise upstream_error(
            "rerank chunks",
            "reranker returned an unexpected response",
            "JSON results with an index for each scored document",
            "the new chunk order cannot be read from that response",
        ) from exc
    if any(index < 0 or index >= len(documents) for index, _score in order):
        raise upstream_error(
            "rerank chunks",
            "reranker returned an unexpected response",
            "each result index to point at one of the submitted documents",
            "an out-of-range index cannot be mapped back to a chunk",
        )
    return order


def _rerank_hit(row: object) -> tuple[int, float | None]:
    if not isinstance(row, dict):
        raise TypeError("rerank result must be an object")
    index = int(row["index"])
    raw = row.get("relevance_score", row.get("score"))
    if raw is None:
        return index, None
    return index, float(raw)


class HttpUpstream:
    def __init__(self, url: str, model: str, server: LlamaServer | None = None) -> None:
        self.url = url
        self.model = model
        self.server = server

    def complete(self, messages: list[dict[str, str]], sampling: dict[str, int | float] | None = None) -> str:
        try:
            return self._complete(messages, sampling)
        except UpstreamError:
            if self.server is None:
                raise
            self.server.ensure()
            self.url = f"{self.server.base_url}/v1/chat/completions"
            return self._complete(messages, sampling)

    def _complete(self, messages: list[dict[str, str]], sampling: dict[str, int | float] | None) -> str:
        self._ready()
        try:
            response = httpx.post(
                self.url,
                json=self._payload(messages, sampling, False),
                timeout=None,
                trust_env=False,
            )
        except httpx.HTTPError as exc:
            raise upstream_error(
            "answer the chat request",
            f"chat backend is unavailable: {exc}",
            "the chat worker to accept the request",
            "the retrieved chunks cannot be turned into an answer",
        ) from exc
        if response.status_code >= 400:
            raise upstream_error(
            "answer the chat request",
            response.text,
            "the chat backend to return a completion",
            "the chat backend rejected the request",
        )
        try:
            return str(response.json()["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise upstream_error(
            "answer the chat request",
            "chat backend returned an unexpected response",
            "JSON with choices[0].message.content",
            "the answer text cannot be read from that response",
        ) from exc

    def stream(self, messages: list[dict[str, str]], sampling: dict[str, int | float] | None = None) -> Iterator[str]:
        try:
            yield from self._stream(messages, sampling)
        except UpstreamError:
            if self.server is None:
                raise
            self.server.ensure()
            self.url = f"{self.server.base_url}/v1/chat/completions"
            yield from self._stream(messages, sampling)

    def _stream(self, messages: list[dict[str, str]], sampling: dict[str, int | float] | None) -> Iterator[str]:
        self._ready()
        try:
            with httpx.stream(
                "POST",
                self.url,
                json=self._payload(messages, sampling, True),
                timeout=None,
                trust_env=False,
            ) as response:
                if response.status_code >= 400:
                    raise upstream_error(
            "answer the chat request",
            response.read().decode("utf-8", errors="replace"),
            "the chat backend to stream a completion",
            "the chat backend rejected the stream",
        )
                for line in response.iter_lines():
                    token = _token_from_sse(line)
                    if token:
                        yield token
        except UpstreamError:
            raise
        except httpx.HTTPError as exc:
            raise upstream_error(
            "answer the chat request",
            f"chat backend is unavailable: {exc}",
            "the chat worker to accept the request",
            "the retrieved chunks cannot be turned into an answer",
        ) from exc

    def _ready(self) -> None:
        if self.server is None:
            return
        self.server.ensure()
        self.url = f"{self.server.base_url}/v1/chat/completions"

    def _payload(
        self,
        messages: list[dict[str, str]],
        sampling: dict[str, int | float] | None,
        stream: bool,
    ) -> dict[str, object]:
        body: dict[str, object] = {"model": self.model, "messages": messages, "stream": stream}
        if sampling:
            body.update(sampling)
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
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise tome_error(
            "start a model worker",
            f"llama-server exited\n{_tail(log_path)}",
            "llama-server to stay up and pass the health check",
            "the worker process stopped before it was ready",
        )
        try:
            response = httpx.get(f"{base_url}/health", timeout=1, trust_env=False)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.2)
    raise tome_error(
            "start a model worker",
            f"llama-server health check timed out\n{_tail(log_path)}",
            "llama-server /health to return 200 within 300 seconds",
            "the worker did not become ready in time",
        )


def _tail(path: Path) -> str:
    try:
        data = path.read_bytes()[-4000:]
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def _die_with_parent() -> None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(1, signal.SIGTERM)
    except Exception:
        return
