from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from tomefile import debug
from tomefile.database import chunk_count, expand_graph, retrieve
from tomefile.errors import BadRequest, TomeError, UpstreamError, bad_request, upstream_error
from tomefile.manifest import Manifest

RerankFn = Callable[[str, list[str], int], list[int] | list[tuple[int, float | None]]]


def create_app(
    manifest: Manifest,
    db_path: Path,
    embed: Callable[[str], list[float]],
    complete: Callable[[list[dict[str, str]], float | None], str],
    stream_tokens: Callable[[list[dict[str, str]], float | None], Iterator[str]],
    *,
    use_graph: bool = False,
    use_hybrid: bool = False,
    rerank: RerankFn | None = None,
    trace: bool = False,
    ui: bool = True,
) -> FastAPI:
    app = FastAPI()
    status = _status(manifest, db_path, rerank is not None, use_graph, use_hybrid)

    if ui:
        @app.get("/", response_class=HTMLResponse)
        def chat_ui() -> str:
            return _ui_html()

        @app.get("/api/status")
        def api_status() -> dict[str, object]:
            return status

    @app.exception_handler(BadRequest)
    def bad_request(_request: object, exc: BadRequest) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": str(exc), "type": "invalid_request_error"}},
        )

    @app.exception_handler(UpstreamError)
    def upstream(_request: object, exc: UpstreamError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"error": {"message": str(exc), "type": "server_error"}},
        )

    @app.exception_handler(TomeError)
    def tome_error(_request: object, exc: TomeError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"error": {"message": str(exc), "type": "server_error"}},
        )

    @app.get("/v1/models")
    def models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": manifest.name, "object": "model", "owned_by": "tomefile"}],
        }

    @app.post("/v1/chat/completions", response_model=None)
    def chat(body: dict = Body()) -> JSONResponse | StreamingResponse:
        query = _last_user_text(body)
        temperature = _temperature(body)
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise bad_request(
            "answer the chat request",
            "stream must be a boolean",
            "stream true or false, or omit stream",
            "the gateway only supports those two response modes",
        )
        started = debug.request_start(query, manifest.query_prefix + query) if trace else 0.0
        clock = time.monotonic()
        retrieve_ms = 0
        try:
            rows = []
            graph_used = False
            if chunk_count(db_path) > 0:
                vector = embed(manifest.query_prefix + query)
                fetch_k = manifest.retrieve_candidates if rerank is not None else manifest.retrieve_top_k
                if fetch_k < manifest.retrieve_top_k:
                    fetch_k = manifest.retrieve_top_k
                rows, _ignored = retrieve(
                    db_path,
                    vector,
                    fetch_k,
                    use_graph=False,
                    use_hybrid=use_hybrid,
                    query=query,
                )
                if trace:
                    debug.vector_hits(rows)
                    if use_hybrid:
                        debug.keyword_hits(db_path, query, fetch_k)
                if rerank is not None and rows:
                    ranked = _rerank_hits(rerank, query, [str(row["text"]) for row in rows], len(rows))
                    if trace:
                        debug.rerank_hits(rows, ranked, manifest.retrieve_top_k)
                    rows = [rows[index] for index, _score in ranked[: manifest.retrieve_top_k]]
                else:
                    rows = rows[: manifest.retrieve_top_k]
                if use_graph:
                    extra = expand_graph(db_path, [int(row["id"]) for row in rows], manifest.retrieve_top_k)
                    if trace:
                        debug.graph_hits(extra)
                    rows = rows + extra
                    graph_used = bool(extra)
            elif trace:
                debug.rag_off()
            if trace:
                debug.prompt_chunks(rows)
            retrieve_ms = int((time.monotonic() - clock) * 1000)
        except (BadRequest, UpstreamError, TomeError):
            raise
        except Exception as exc:
            raise upstream_error(
            "answer the chat request",
            f"retrieval failed: {exc}",
            "the embedder, index, and optional reranker to return chunks",
            "the chat model cannot answer without retrieved context",
        ) from exc
        context = "\n\n".join(str(row["text"]) for row in rows)
        rendered = manifest.system_prompt.replace("{context}", context).replace("{query}", query)
        messages = _outgoing_messages(rendered, body["messages"])
        tome = _tome_object(manifest, rows, graph_used if use_graph else None, retrieve_ms, rerank is not None)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        if stream:
            if trace:
                debug.answer_done(started, None, stream=True)
            return StreamingResponse(
                _events(completion_id, tome, stream_tokens(messages, temperature), clock),
                media_type="text/event-stream",
            )
        gen_started = time.monotonic()
        content = complete(messages, temperature)
        tome["generate_ms"] = int((time.monotonic() - gen_started) * 1000)
        tome["total_ms"] = int((time.monotonic() - clock) * 1000)
        if trace:
            debug.answer_done(started, content, stream=False)
        return JSONResponse(_completion(completion_id, content, tome))

    return app


def _events(
    completion_id: str,
    tome: dict[str, object],
    tokens: Iterator[str],
    clock: float,
) -> Iterator[str]:
    gen_started = time.monotonic()
    try:
        for token in tokens:
            yield _sse(_chunk(completion_id, token, None, tome))
        tome = dict(tome)
        tome["generate_ms"] = int((time.monotonic() - gen_started) * 1000)
        tome["total_ms"] = int((time.monotonic() - clock) * 1000)
        yield _sse(_chunk(completion_id, "", "stop", tome))
        yield "data: [DONE]\n\n"
    except UpstreamError as exc:
        yield _sse({"error": {"message": str(exc), "type": "server_error"}})


def _completion(completion_id: str, content: str, tome: dict[str, object]) -> dict[str, object]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "tomefile": tome,
    }


def _chunk(
    completion_id: str,
    content: str,
    finish: str | None,
    tome: dict[str, object],
) -> dict[str, object]:
    delta: dict[str, str] = {"content": content} if content else {}
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "tomefile": tome,
    }


def _sse(body: dict[str, object]) -> str:
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


def _tome_object(
    manifest: Manifest,
    rows: list[dict[str, object]],
    graph_used: bool | None,
    retrieve_ms: int,
    rerank_on: bool,
) -> dict[str, object]:
    body: dict[str, object] = {
        "id": manifest.id,
        "revision": manifest.revision,
        "rag": bool(rows),
        "retrieve_ms": retrieve_ms,
        "models": _models(manifest, rerank_on),
        "sources": [
            {
                "source": row["source"],
                "start": row["start"],
                "end": row["end"],
                "text": row["text"],
            }
            for row in rows
        ],
    }
    if graph_used is not None:
        body["graph"] = graph_used
    if manifest.knowledge.attribution:
        body["license"] = manifest.knowledge.name
    return body


def _outgoing_messages(system: str, incoming: list[dict]) -> list[dict[str, str]]:
    outgoing = [{"role": "system", "content": system}]
    for message in incoming:
        role = message.get("role")
        if role == "system":
            continue
        if role not in {"user", "assistant"}:
            raise bad_request(
            "answer the chat request",
            "messages contain an unsupported role",
            "each message role to be user, assistant, or system",
            "the gateway drops system messages and forwards user and assistant turns",
        )
        content = message.get("content")
        if not isinstance(content, str):
            raise bad_request(
            "answer the chat request",
            "message content must be a string",
            "each message content as a string",
            "the gateway does not accept multimodal or null content",
        )
        outgoing.append({"role": role, "content": content})
    return outgoing


def _last_user_text(body: dict) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        raise bad_request(
            "answer the chat request",
            "messages must be a list",
            "messages as a JSON array of role/content objects",
            "the query is taken from the last user message",
        )
    for message in reversed(messages):
        if not isinstance(message, dict):
            raise bad_request(
            "answer the chat request",
            "messages must be objects",
            "each messages item to be an object with role and content",
            "a non-object message cannot be read",
        )
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            raise bad_request(
            "answer the chat request",
            "message content must be a string",
            "each message content as a string",
            "the gateway does not accept multimodal or null content",
        )
        if content.strip() == "":
            raise bad_request(
            "answer the chat request",
            "the user message is empty",
            "a non-empty user message",
            "retrieval needs a query",
        )
        return content
    raise bad_request(
            "answer the chat request",
            "no user message",
            "at least one messages item with role user",
            "the query is taken from the last user message",
        )


def _rerank_hits(
    rerank: RerankFn,
    query: str,
    documents: list[str],
    top_n: int,
) -> list[tuple[int, float | None]]:
    raw = rerank(query, documents, top_n)
    hits: list[tuple[int, float | None]] = []
    for item in raw:
        if isinstance(item, tuple):
            hits.append((int(item[0]), None if item[1] is None else float(item[1])))
        else:
            hits.append((int(item), None))
    return hits


def _models(manifest: Manifest, rerank_on: bool) -> dict[str, object]:
    chat = None
    if isinstance(manifest.chat, str):
        chat = manifest.chat
    elif manifest.chat is not None:
        chat = manifest.chat.filename
    rerank = manifest.rerank_id or None
    if not rerank_on:
        rerank = None
    return {
        "embed": manifest.embedding_id,
        "chat": chat or manifest.name,
        "rerank": rerank,
    }


def _status(
    manifest: Manifest,
    db_path: Path,
    rerank_on: bool,
    graph_on: bool,
    hybrid_on: bool,
) -> dict[str, object]:
    chunks = chunk_count(db_path)
    return {
        "name": manifest.name,
        "id": manifest.id,
        "revision": manifest.revision,
        "chunks": chunks,
        "rag": chunks > 0,
        "graph": graph_on,
        "hybrid": hybrid_on,
        "models": _models(manifest, rerank_on and chunks > 0),
    }


def _ui_html() -> str:
    path = Path(__file__).with_name("ui") / "index.html"
    return path.read_text(encoding="utf-8")


def _temperature(body: dict) -> float | None:
    if "temperature" not in body:
        return None
    value = body["temperature"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise bad_request(
            "answer the chat request",
            "temperature must be a number",
            "temperature as a number, or omit it",
            "the chat backend receives temperature only when it is numeric",
        )
    return float(value)
