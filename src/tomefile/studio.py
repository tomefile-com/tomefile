from __future__ import annotations

import shlex
import threading
import uuid
from pathlib import Path

from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from tomefile.chunking import discover_documents
from tomefile.crypto import load_key
from tomefile.errors import TomeError, tome_error
from tomefile.inspecting import inspect_archive_data
from tomefile.manifest import DEFAULT_PROMPT, require_system_prompt
from tomefile.models import list_cached_models

_JOBS: dict[str, dict[str, object]] = {}
_BUILD_LOCK = threading.Lock()


def create_studio_app(cache_root: Path, config_root: Path) -> FastAPI:
    app = FastAPI()

    @app.exception_handler(TomeError)
    def tome_error_handler(_request: object, exc: TomeError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})

    @app.get("/", response_class=HTMLResponse)
    def studio_ui() -> str:
        return Path(__file__).with_name("ui").joinpath("studio.html").read_text(encoding="utf-8")

    @app.get("/api/models")
    def models() -> dict[str, object]:
        return {"models": list_cached_models(cache_root)}

    @app.get("/api/fs")
    def filesystem(path: str | None = None) -> dict[str, object]:
        if not path:
            return _list_dir(Path.cwd())
        target = Path(path).expanduser()
        if target.is_file():
            target = target.parent
        return _list_dir(target)

    @app.post("/api/docs")
    def docs(body: dict = Body()) -> dict[str, object]:
        folder = _existing_dir(body.get("path"), "read the document folder")
        files = [document.source for document in discover_documents(folder)]
        return {"path": str(folder), "files": files, "count": len(files)}

    @app.post("/api/inspect")
    def inspect(body: dict = Body()) -> dict[str, object]:
        path = _existing_file(body.get("path"), "inspect the .tome")
        key_path = _optional_file(body.get("key"), "inspect the .tome")
        return inspect_archive_data(path, chunks=True, key=None if key_path is None else load_key(key_path))

    @app.post("/api/command")
    def command(body: dict = Body()) -> dict[str, object]:
        spec = _build_spec(body)
        return {"command": _build_command(spec)}

    @app.post("/api/merge-command")
    def merge_command(body: dict = Body()) -> dict[str, object]:
        spec = _merge_spec(body)
        return {"command": _merge_command(spec)}

    @app.post("/api/merge")
    def merge(body: dict = Body()) -> dict[str, object]:
        from tomefile.merge import merge_tomes

        spec = _merge_spec(body)
        left = spec["left"]
        right = spec["right"]
        output = spec["output"]
        assert isinstance(left, Path) and isinstance(right, Path) and isinstance(output, Path)
        merge_tomes(
            left,
            right,
            output,
            package_id=str(spec["package_id"]),
            name=None if spec["name"] in {None, ""} else str(spec["name"]),
            prefix_left=str(spec["prefix_left"] or ""),
            prefix_right=str(spec["prefix_right"] or ""),
            key=None if not isinstance(spec["key"], Path) else load_key(spec["key"]),
            sign_key=spec["sign"] if isinstance(spec["sign"], Path) else None,
            signer=None if spec["signer"] in {None, ""} else str(spec["signer"]),
            config_root=config_root,
        )
        return {"output": str(spec["output"])}

    @app.post("/api/build")
    def build(body: dict = Body()) -> dict[str, object]:
        spec = _build_spec(body)
        if not _BUILD_LOCK.acquire(blocking=False):
            raise tome_error(
                "build the .tome",
                "another studio build is already running",
                "one build at a time",
                "studio starts one embedder and writes one archive",
            )
        job_id = uuid.uuid4().hex[:12]
        _JOBS[job_id] = {"id": job_id, "state": "running", "output": str(spec["output"]), "error": None}
        thread = threading.Thread(
            target=_run_build,
            args=(job_id, spec, cache_root, config_root),
            daemon=True,
        )
        thread.start()
        return {"id": job_id, "state": "running"}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, object]:
        found = _JOBS.get(job_id)
        if found is None:
            raise tome_error(
                "read the studio job",
                f"job {job_id} is missing",
                "a job id returned by /api/build",
                "studio only tracks builds started in this process",
            )
        return found

    return app


def _run_build(job_id: str, spec: dict[str, object], cache_root: Path, config_root: Path) -> None:
    from tomefile.build import build_tome, next_revision
    from tomefile.cli import _LazyEmbedder
    from tomefile.pack import pack_tome

    worker = None
    try:
        embedder = spec["embedder"]
        assert isinstance(embedder, Path)
        worker = _LazyEmbedder(
            embedder,
            ngl=spec["gpu_layers"] if isinstance(spec["gpu_layers"], int) else None,
            threads=spec["threads"] if isinstance(spec["threads"], int) else None,
        )
        output = spec["output"]
        assert isinstance(output, Path)
        package_id = str(spec["package_id"])
        revision = next_revision(output, package_id, spec["revision"] if isinstance(spec["revision"], int) else None)
        key_path = spec["key"]
        sign_path = spec["sign"]
        build_tome(
            spec["input_dir"],
            output,
            package_id=package_id,
            revision=revision,
            model=embedder,
            embed_id=str(spec["embedder_id"]),
            embed_license_name=str(spec["embedder_license"]),
            embed=worker,
            name=None if spec["name"] in {None, ""} else str(spec["name"]),
            knowledge_license=str(spec["knowledge_license"]),
            knowledge_commercial=bool(spec["knowledge_commercial"]),
            knowledge_redistribute=bool(spec["knowledge_redistribute"]),
            attribution=not bool(spec["no_attribution"]),
            redistribute_embed=not bool(spec["no_redistribute_embed"]),
            embed_model=bool(spec["embed_model"]),
            recommended_llm=str(spec["recommended_llm"] or ""),
            sign_key=sign_path if isinstance(sign_path, Path) else None,
            signer=None if spec["signer"] in {None, ""} else str(spec["signer"]),
            cache_root=cache_root,
            top_k=int(spec["top_k"]),
            query_prefix=str(spec["query_prefix"] or ""),
            passage_prefix=str(spec["passage_prefix"] or ""),
            chunk_size=int(spec["chunk_size"]),
            chunk_overlap=int(spec["chunk_overlap"]),
            key=None if not isinstance(key_path, Path) else load_key(key_path),
            system_prompt=None if spec["system_prompt"] in {None, ""} else str(spec["system_prompt"]),
        )
        llm = spec["llm"]
        reranker = spec["reranker"]
        if isinstance(llm, Path) or isinstance(reranker, Path):
            pack_tome(
                output,
                output,
                llm=None if not isinstance(llm, Path) else str(llm),
                chat_license=None if spec["chat_license"] in {None, ""} else str(spec["chat_license"]),
                cache_root=cache_root,
                config_root=config_root,
                embed=isinstance(llm, Path),
                redistributable=isinstance(llm, Path),
                reranker=None if not isinstance(reranker, Path) else str(reranker),
                rerank_id=None if spec["rerank_id"] in {None, ""} else str(spec["rerank_id"]),
                rerank_license=None if spec["rerank_license"] in {None, ""} else str(spec["rerank_license"]),
                embed_reranker=isinstance(reranker, Path),
                rerank_candidates=spec["rerank_candidates"] if isinstance(spec["rerank_candidates"], int) else None,
                sign_key=sign_path if isinstance(sign_path, Path) else None,
                signer=None if spec["signer"] in {None, ""} else str(spec["signer"]),
                key=None if not isinstance(key_path, Path) else load_key(key_path),
            )
        _JOBS[job_id] = {"id": job_id, "state": "done", "output": str(output), "error": None}
    except Exception as exc:
        message = str(exc) if isinstance(exc, TomeError) else f"{type(exc).__name__}: {exc}"
        _JOBS[job_id] = {
            "id": job_id,
            "state": "error",
            "output": str(spec["output"]),
            "error": message,
        }
    finally:
        if worker is not None:
            worker.stop()
        _BUILD_LOCK.release()


def _build_spec(body: dict) -> dict[str, object]:
    input_dir = _existing_dir(body.get("input_dir"), "build the .tome")
    embedder = _existing_file(body.get("embedder"), "build the .tome")
    output = Path(str(body.get("output") or "")).expanduser()
    if output.suffix.lower() != ".tome":
        raise tome_error(
            "build the .tome",
            "output must end in .tome",
            "an output path ending in .tome",
            "build writes one archive, not a folder or another extension",
        )
    package_id = str(body.get("package_id") or "").strip()
    embedder_id = str(body.get("embedder_id") or "").strip()
    embedder_license = str(body.get("embedder_license") or "").strip()
    if not package_id or not embedder_id or not embedder_license:
        raise tome_error(
            "build the .tome",
            "id, embedder id, and embedder license are required",
            "package id, embedder id, and embedder license",
            "the manifest records those three values",
        )
    llm = _optional_file(body.get("llm"), "build the .tome")
    reranker = _optional_file(body.get("reranker"), "build the .tome")
    chat_license = str(body.get("chat_license") or "").strip()
    rerank_id = str(body.get("rerank_id") or "").strip()
    rerank_license = str(body.get("rerank_license") or "").strip()
    if llm is not None and not chat_license:
        raise tome_error(
            "build the .tome",
            "chat license is required with a chat model",
            "a chat license such as gemma",
            "the manifest records the chat model license when a chat model is packed",
        )
    if reranker is not None and (not rerank_id or not rerank_license):
        raise tome_error(
            "build the .tome",
            "rerank id and rerank license are required with a reranker",
            "rerank id and rerank license for the reranker being packed",
            "serve later checks which reranker the file expects",
        )
    system_prompt = str(body.get("system_prompt") or "").strip()
    if system_prompt:
        require_system_prompt(system_prompt, "build the .tome")
    return {
        "input_dir": input_dir,
        "package_id": package_id,
        "revision": _optional_int(body.get("revision")),
        "embedder": embedder,
        "embedder_id": embedder_id,
        "embedder_license": embedder_license,
        "output": output,
        "name": str(body.get("name") or "").strip(),
        "knowledge_license": str(body.get("knowledge_license") or "internal").strip() or "internal",
        "knowledge_commercial": bool(body.get("knowledge_commercial")),
        "knowledge_redistribute": bool(body.get("knowledge_redistribute")),
        "no_attribution": bool(body.get("no_attribution")),
        "no_redistribute_embed": bool(body.get("no_redistribute_embed")),
        "embed_model": bool(body.get("embed_model")),
        "recommended_llm": str(body.get("recommended_llm") or "").strip(),
        "top_k": _int(body.get("top_k"), 3),
        "query_prefix": str(body.get("query_prefix") or ""),
        "passage_prefix": str(body.get("passage_prefix") or ""),
        "chunk_size": _int(body.get("chunk_size"), 500),
        "chunk_overlap": _int(body.get("chunk_overlap"), 0),
        "llm": llm,
        "chat_license": chat_license,
        "reranker": reranker,
        "rerank_id": rerank_id,
        "rerank_license": rerank_license,
        "rerank_candidates": _optional_int(body.get("rerank_candidates")),
        "key": _optional_file(body.get("key"), "build the .tome"),
        "sign": _optional_file(body.get("sign"), "build the .tome"),
        "signer": str(body.get("signer") or "").strip(),
        "system_prompt": system_prompt or DEFAULT_PROMPT,
        "gpu_layers": _optional_int(body.get("gpu_layers")),
        "threads": _optional_int(body.get("threads")),
    }


def _merge_spec(body: dict) -> dict[str, object]:
    left = _existing_file(body.get("left"), "merge the .tome files")
    right = _existing_file(body.get("right"), "merge the .tome files")
    output = Path(str(body.get("output") or "")).expanduser()
    if output.suffix.lower() != ".tome":
        raise tome_error(
            "merge the .tome files",
            "output must end in .tome",
            "an output path ending in .tome",
            "merge writes one archive",
        )
    package_id = str(body.get("package_id") or "").strip()
    if not package_id:
        raise tome_error(
            "merge the .tome files",
            "id is required",
            "a reverse-DNS package id",
            "the merged file needs its own identity",
        )
    return {
        "left": left,
        "right": right,
        "output": output,
        "package_id": package_id,
        "name": str(body.get("name") or "").strip(),
        "prefix_left": str(body.get("prefix_left") or "").strip(),
        "prefix_right": str(body.get("prefix_right") or "").strip(),
        "key": _optional_file(body.get("key"), "merge the .tome files"),
        "sign": _optional_file(body.get("sign"), "merge the .tome files"),
        "signer": str(body.get("signer") or "").strip(),
    }


def _merge_command(spec: dict[str, object]) -> str:
    parts = [
        "tomefile",
        "merge",
        str(spec["left"]),
        str(spec["right"]),
        "--id",
        str(spec["package_id"]),
        "--output",
        str(spec["output"]),
    ]
    if spec["name"]:
        parts.extend(["--name", str(spec["name"])])
    if spec["prefix_left"]:
        parts.extend(["--prefix-left", str(spec["prefix_left"])])
    if spec["prefix_right"]:
        parts.extend(["--prefix-right", str(spec["prefix_right"])])
    if isinstance(spec["key"], Path):
        parts.extend(["--key", str(spec["key"])])
    if isinstance(spec["sign"], Path):
        parts.extend(["--sign", str(spec["sign"])])
        if spec["signer"]:
            parts.extend(["--signer", str(spec["signer"])])
    return " ".join(shlex.quote(part) for part in parts)


def _build_command(spec: dict[str, object]) -> str:
    parts = [
        "tomefile",
        "build",
        str(spec["input_dir"]),
        "--id",
        str(spec["package_id"]),
        "--embedder",
        str(spec["embedder"]),
        "--embedder-id",
        str(spec["embedder_id"]),
        "--embedder-license",
        str(spec["embedder_license"]),
        "--output",
        str(spec["output"]),
    ]
    if spec["name"]:
        parts.extend(["--name", str(spec["name"])])
    if spec["revision"] is not None:
        parts.extend(["--revision", str(spec["revision"])])
    if spec["embed_model"]:
        parts.append("--embed-model")
    if spec["query_prefix"]:
        parts.extend(["--query-prefix", str(spec["query_prefix"])])
    if spec["passage_prefix"]:
        parts.extend(["--passage-prefix", str(spec["passage_prefix"])])
    if spec["top_k"] != 3:
        parts.extend(["--top-k", str(spec["top_k"])])
    if spec["chunk_size"] != 500:
        parts.extend(["--chunk-size", str(spec["chunk_size"])])
    if spec["chunk_overlap"] != 0:
        parts.extend(["--chunk-overlap", str(spec["chunk_overlap"])])
    if spec["system_prompt"] and spec["system_prompt"] != DEFAULT_PROMPT:
        parts.extend(["--system-prompt", str(spec["system_prompt"])])
    if isinstance(spec["llm"], Path):
        parts.extend(["--llm", str(spec["llm"]), "--chat-license", str(spec["chat_license"])])
    if isinstance(spec["reranker"], Path):
        parts.extend(
            [
                "--reranker",
                str(spec["reranker"]),
                "--rerank-id",
                str(spec["rerank_id"]),
                "--rerank-license",
                str(spec["rerank_license"]),
            ]
        )
    if spec["rerank_candidates"] is not None:
        parts.extend(["--rerank-candidates", str(spec["rerank_candidates"])])
    if isinstance(spec["key"], Path):
        parts.extend(["--key", str(spec["key"])])
    if isinstance(spec["sign"], Path):
        parts.extend(["--sign", str(spec["sign"])])
        if spec["signer"]:
            parts.extend(["--signer", str(spec["signer"])])
    if spec["gpu_layers"] is not None:
        parts.extend(["--gpu-layers", str(spec["gpu_layers"])])
    if spec["threads"] is not None:
        parts.extend(["--threads", str(spec["threads"])])
    return " ".join(shlex.quote(part) for part in parts)


def _list_dir(path: Path) -> dict[str, object]:
    folder = path.expanduser().resolve()
    if not folder.is_dir():
        raise tome_error(
            "browse the filesystem",
            f"{folder} is not a directory",
            "an existing directory path",
            "studio lists folders so a .tome or GGUF can be picked",
        )
    entries: list[dict[str, object]] = []
    try:
        children = sorted(folder.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    except OSError as exc:
        raise tome_error(
            "browse the filesystem",
            str(exc),
            "a readable directory",
            "studio cannot list a folder it cannot open",
        ) from exc
    for child in children:
        if child.name.startswith("."):
            continue
        entries.append(
            {
                "name": child.name,
                "path": str(child),
                "dir": child.is_dir(),
                "bytes": child.stat().st_size if child.is_file() else None,
            }
        )
    return {
        "path": str(folder),
        "parent": str(folder.parent),
        "home": str(Path.home()),
        "cwd": str(Path.cwd()),
        "entries": entries,
    }


def _existing_dir(value: object, task: str) -> Path:
    path = Path(str(value or "")).expanduser()
    if not path.is_dir():
        raise tome_error(task, f"{path} is not a directory", "an existing directory", "studio needs a real folder path")
    return path.resolve()


def _existing_file(value: object, task: str) -> Path:
    path = Path(str(value or "")).expanduser()
    if not path.is_file():
        raise tome_error(task, f"{path} is not a file", "an existing file path", "studio needs a real file path")
    return path.resolve()


def _optional_file(value: object, task: str) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    return _existing_file(text, task)


def _int(value: object, default: int) -> int:
    if value in {None, ""}:
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise tome_error(
            "build the .tome",
            f"{value} is not an integer",
            "an integer field",
            "studio passes the same numeric flags as the CLI",
        ) from exc


def _optional_int(value: object) -> int | None:
    if value in {None, ""}:
        return None
    return _int(value, 0)
