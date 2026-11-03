from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from tomefile.database import retrieve
from tomefile.errors import BadRequest, TomeError, UpstreamError
from tomefile.manifest import Manifest


def create_app(
    manifest: Manifest,
    db_path: Path,
    embed: Callable[[str], list[float]],
    complete: Callable[[list[dict[str, str]], float | None], str],
    stream_tokens: Callable[[list[dict[str, str]], float | None], Iterator[str]],
    *,
    use_graph: bool = False,
) -> FastAPI:
    app = FastAPI()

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
            raise BadRequest("stream must be a boolean")
        try:
            vector = embed(query)
            rows, graph_used = retrieve(
                db_path,
                vector,
                manifest.retrieve_top_k,
                use_graph=use_graph,
            )
        except (BadRequest, UpstreamError, TomeError):
            raise
        except Exception as exc:
            raise UpstreamError(f"retrieval failed: {exc}") from exc
        context = "\n\n".join(str(row["text"]) for row in rows)
        rendered = manifest.system_prompt.replace("{context}", context).replace("{query}", query)
        messages = _outgoing_messages(rendered, body["messages"])
        tome = _tome_object(manifest, rows, graph_used if use_graph else None)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        if stream:
            return StreamingResponse(
                _events(completion_id, tome, stream_tokens(messages, temperature)),
                media_type="text/event-stream",
            )
        content = complete(messages, temperature)
        return JSONResponse(_completion(completion_id, content, tome))

    return app


def _events(completion_id: str, tome: dict[str, object], tokens: Iterator[str]) -> Iterator[str]:
    try:
        for token in tokens:
            yield _sse(_chunk(completion_id, token, None, tome))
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
) -> dict[str, object]:
    body: dict[str, object] = {
        "id": manifest.id,
        "revision": manifest.revision,
        "sources": [
            {"source": row["source"], "start": row["start"], "end": row["end"]} for row in rows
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
            raise BadRequest("messages contain an unsupported role")
        content = message.get("content")
        if not isinstance(content, str):
            raise BadRequest("message content must be a string")
        outgoing.append({"role": role, "content": content})
    return outgoing


def _last_user_text(body: dict) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        raise BadRequest("messages must be a list")
    for message in reversed(messages):
        if not isinstance(message, dict):
            raise BadRequest("messages must be objects")
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            raise BadRequest("message content must be a string")
        if content.strip() == "":
            raise BadRequest("the user message is empty")
        return content
    raise BadRequest("no user message")


def _temperature(body: dict) -> float | None:
    if "temperature" not in body:
        return None
    value = body["temperature"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequest("temperature must be a number")
    return float(value)
