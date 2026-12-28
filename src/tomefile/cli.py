from __future__ import annotations

import atexit
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import typer
import uvicorn
from fastapi import FastAPI

from tomefile import __version__
from tomefile.crypto import load_key, write_key
from tomefile.errors import TomeError, tome_error
from tomefile.opening import prepare
from tomefile.runtime import HttpUpstream, LlamaServer, choose_port

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_show_version,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    pass


def _stop_servers(*servers: LlamaServer | None) -> None:
    for server in servers:
        if server is not None:
            server.stop()


def _cache_root() -> Path:
    return Path.home() / ".cache" / "tomefile"


def _config_root() -> Path:
    return Path.home() / ".config" / "tomefile"


class _LazyEmbedder:
    # llama-server starts on the first embed(), so flag errors fail first
    def __init__(self, model: Path, *, ngl: int | None = None, threads: int | None = None) -> None:
        self.model = model
        self.ngl = ngl
        self.threads = threads
        self.server: LlamaServer | None = None

    def __call__(self, text: str) -> list[float]:
        if self.server is None:
            self.server = LlamaServer(self.model, embeddings=True, ngl=self.ngl, threads=self.threads)
            self.server.start()
        return self.server.embed(text)

    def many(self, texts: list[str]) -> list[list[float]]:
        if self.server is None:
            self.server = LlamaServer(self.model, embeddings=True, ngl=self.ngl, threads=self.threads)
            self.server.start()
        return self.server.embed_many(texts)

    def stop(self) -> None:
        if self.server is not None:
            self.server.stop()


class _ServerEmbedder:
    def __init__(self, server: LlamaServer) -> None:
        self.server = server

    def __call__(self, text: str) -> list[float]:
        return self.server.embed(text)

    def many(self, texts: list[str]) -> list[list[float]]:
        return self.server.embed_many(texts)


def _rag_off_embed(_text: str) -> list[float]:
    raise tome_error(
        "serve the .tome",
        "RAG is off because this file has no chunks",
        "a .tome with indexed documents, or a query that does not need retrieval",
        "the embed worker is not started when the knowledge base is empty",
    )


def _fail(exc: BaseException) -> None:
    from tomefile.term import format_error

    if isinstance(exc, TomeError) and "Problem:" in str(exc):
        typer.echo(format_error(str(exc)), err=True)
    else:
        typer.echo(
            format_error(
                str(
                    tome_error(
                        "run this command",
                        f"{type(exc).__name__}: {exc}",
                        "a completed command with valid inputs",
                        "an unexpected failure escaped the normal checks",
                    )
                )
            ),
            err=True,
        )
    raise typer.Exit(code=1)


@app.command()
def doctor() -> None:
    """Check Python packages and llama.cpp."""
    from tomefile.llama import doctor as run_doctor

    from tomefile.term import style_doctor

    report, code = run_doctor()
    typer.echo(style_doctor(report))
    if code:
        raise typer.Exit(code=code)


@app.command("install-llama")
def install_llama(
    cuda: bool = typer.Option(False, "--cuda"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Download llama.cpp and build llama-server."""
    from tomefile.llama import install_llama as run_install

    try:
        path = run_install(cuda=cuda, force=force)
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(str(path))


@app.command("sign-keygen")
def sign_keygen(
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Write a new Ed25519 signing key and print the public key."""
    from tomefile.signing import write_sign_key

    try:
        public = write_sign_key(output)
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(str(output))
    typer.echo(public)


@app.command()
def pubkey(
    sign: Path = typer.Option(..., "--sign", exists=True, dir_okay=False),
) -> None:
    """Print the base64 public key for a signing key."""
    from tomefile.signing import public_key_b64

    try:
        typer.echo(public_key_b64(sign))
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)


trust_app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(trust_app, name="trust")


@trust_app.command("add")
def trust_add(
    signer: str = typer.Option(..., "--signer"),
    pubkey: str | None = typer.Option(None, "--pubkey"),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
) -> None:
    """Trust a publisher public key."""
    from tomefile.signing import public_key_b64, trust_signer

    try:
        if bool(pubkey) == bool(sign):
            raise tome_error(
                "trust a signer",
                "trust add needs exactly one of --pubkey or --sign",
                "--pubkey with a base64 public key, or --sign with the private key file",
                "the trust store keeps one public key per signer",
            )
        public = pubkey if pubkey is not None else public_key_b64(sign)  # type: ignore[arg-type]
        path = trust_signer(_config_root(), signer, public)
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(str(path))


@trust_app.command("list")
def trust_list() -> None:
    """List trusted publishers."""
    from tomefile.signing import list_trusted

    rows = list_trusted(_config_root())
    if not rows:
        typer.echo("no trusted signers")
        return
    for signer, public in rows:
        typer.echo(f"{signer} {public}")


@trust_app.command("remove")
def trust_remove(
    signer: str = typer.Option(..., "--signer"),
) -> None:
    """Remove a trusted publisher."""
    from tomefile.signing import remove_trusted

    try:
        remove_trusted(_config_root(), signer)
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(signer)


@app.command()
def keygen(
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Write a new company key file."""
    try:
        write_key(output)
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(str(output))


@app.command()
def build(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True),
    package_id: str = typer.Option(..., "--id"),
    revision: int | None = typer.Option(None, "--revision"),
    embedder: Path = typer.Option(..., "--embedder", exists=True, dir_okay=False),
    embedder_id: str = typer.Option(..., "--embedder-id"),
    embedder_license: str = typer.Option(..., "--embedder-license"),
    output: Path = typer.Option(..., "--output"),
    name: str | None = typer.Option(None, "--name"),
    knowledge_license: str = typer.Option("internal", "--knowledge-license"),
    knowledge_commercial: bool = typer.Option(False, "--knowledge-commercial"),
    knowledge_redistribute: bool = typer.Option(False, "--knowledge-redistribute"),
    no_attribution: bool = typer.Option(False, "--no-attribution"),
    no_redistribute_embed: bool = typer.Option(False, "--no-redistribute-embed"),
    embed_model: bool = typer.Option(False, "--embed-model"),
    recommended_llm: str = typer.Option("", "--recommended-llm"),
    top_k: int = typer.Option(3, "--top-k"),
    query_prefix: str = typer.Option("", "--query-prefix"),
    passage_prefix: str = typer.Option("", "--passage-prefix"),
    chunk_size: int = typer.Option(500, "--chunk-size"),
    chunk_overlap: int = typer.Option(0, "--chunk-overlap"),
    batch_size: int = typer.Option(0, "--batch-size"),
    llm: Path | None = typer.Option(None, "--llm", exists=True, dir_okay=False),
    chat_license: str | None = typer.Option(None, "--chat-license"),
    reranker: Path | None = typer.Option(None, "--reranker", exists=True, dir_okay=False),
    rerank_id: str | None = typer.Option(None, "--rerank-id"),
    rerank_license: str | None = typer.Option(None, "--rerank-license"),
    rerank_candidates: int | None = typer.Option(None, "--rerank-candidates"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
    signer: str | None = typer.Option(None, "--signer"),
    system_prompt: str | None = typer.Option(None, "--system-prompt"),
    gpu_layers: int | None = typer.Option(None, "--gpu-layers", "-ngl"),
    threads: int | None = typer.Option(None, "--threads", "-t"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    """Chunk documents, embed them, and write a .tome archive. An empty input directory writes a model-only file."""
    from tomefile.build import build_tome, next_revision
    from tomefile.pack import pack_tome

    if llm is not None and not chat_license:
        _fail(tome_error(
            "build the .tome",
            "--chat-license is required with --llm",
            "--chat-license naming the chat model license, for example gemma",
            "the manifest records the chat model license when a chat model is packed",
        ))
    if reranker is not None and (not rerank_id or not rerank_license):
        _fail(tome_error(
            "build the .tome",
            "--rerank-id and --rerank-license are required with --reranker",
            "--rerank-id and --rerank-license for the reranker being packed",
            "serve later checks which reranker the file expects",
        ))
    worker = _LazyEmbedder(embedder, ngl=gpu_layers, threads=threads)
    try:
        revision = next_revision(output, package_id, revision)
        build_tome(
            input_dir,
            output,
            package_id=package_id,
            revision=revision,
            model=embedder,
            embed_id=embedder_id,
            embed_license_name=embedder_license,
            embed=worker,
            name=name,
            knowledge_license=knowledge_license,
            knowledge_commercial=knowledge_commercial,
            knowledge_redistribute=knowledge_redistribute,
            attribution=not no_attribution,
            redistribute_embed=not no_redistribute_embed,
            embed_model=embed_model,
            recommended_llm=recommended_llm,
            sign_key=sign,
            signer=signer,
            cache_root=_cache_root(),
            top_k=top_k,
            query_prefix=query_prefix,
            passage_prefix=passage_prefix,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
            key=None if key is None else load_key(key),
            trace=debug,
            system_prompt=system_prompt,
        )
        if llm is not None or reranker is not None:
            pack_tome(
                output,
                output,
                llm=None if llm is None else str(llm),
                chat_license=chat_license,
                cache_root=_cache_root(),
                config_root=_config_root(),
                embed=llm is not None,
                redistributable=llm is not None,
                reranker=None if reranker is None else str(reranker),
                rerank_id=rerank_id,
                rerank_license=rerank_license,
                embed_reranker=reranker is not None,
                rerank_candidates=rerank_candidates,
                sign_key=sign,
                signer=signer,
                key=None if key is None else load_key(key),
            )
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    finally:
        worker.stop()
    typer.echo(str(output))


@app.command()
def pack(
    source: Path = typer.Argument(..., exists=True, dir_okay=False),
    llm: str | None = typer.Option(None, "--llm"),
    chat_license: str | None = typer.Option(None, "--chat-license"),
    output: Path = typer.Option(..., "--output"),
    chat_commercial: bool = typer.Option(False, "--chat-commercial"),
    embed: bool = typer.Option(False, "--embed"),
    redistributable: bool = typer.Option(False, "--redistributable"),
    reranker: str | None = typer.Option(None, "--reranker"),
    rerank_id: str | None = typer.Option(None, "--rerank-id"),
    rerank_license: str | None = typer.Option(None, "--rerank-license"),
    embed_reranker: bool = typer.Option(False, "--embed-reranker"),
    rerank_candidates: int | None = typer.Option(None, "--rerank-candidates"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
    signer: str | None = typer.Option(None, "--signer"),
) -> None:
    """Add a chat model or a reranker to a .tome."""
    from tomefile.pack import pack_tome

    try:
        pack_tome(
            source,
            output,
            llm=llm,
            chat_license=chat_license,
            cache_root=_cache_root(),
            config_root=_config_root(),
            chat_commercial=chat_commercial,
            embed=embed,
            redistributable=redistributable,
            reranker=reranker,
            rerank_id=rerank_id,
            rerank_license=rerank_license,
            embed_reranker=embed_reranker,
            rerank_candidates=rerank_candidates,
            sign_key=sign,
            signer=signer,
            key=None if key is None else load_key(key),
        )
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(str(output))


@app.command()
def graph(
    source: Path = typer.Argument(..., exists=True, dir_okay=False),
    graph_input: Path = typer.Option(..., "--input", exists=True, dir_okay=False),
    output: Path = typer.Option(..., "--output"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
) -> None:
    """Write graph tables into a .tome."""
    from tomefile.graph import install_graph

    try:
        install_graph(source, graph_input, output, _config_root(), None if key is None else load_key(key))
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(str(output))


@app.command()
def add(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    knowledge: Path = typer.Argument(..., exists=True),
    output: Path = typer.Option(..., "--output"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
    signer: str | None = typer.Option(None, "--signer"),
    debug: bool = typer.Option(False, "--debug"),
    batch_size: int = typer.Option(0, "--batch-size"),
    gpu_layers: int | None = typer.Option(None, "--gpu-layers", "-ngl"),
    threads: int | None = typer.Option(None, "--threads", "-t"),
) -> None:
    """Add or replace documents in a .tome and bump the revision."""
    _change_knowledge("add", file, knowledge, output, sign, signer, key, debug, batch_size, gpu_layers, threads)


@app.command()
def remove(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    document: str = typer.Argument(...),
    output: Path = typer.Option(..., "--output"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
    signer: str | None = typer.Option(None, "--signer"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    """Remove one indexed document from a .tome and bump the revision."""
    _change_knowledge("remove", file, document, output, sign, signer, key, debug)


def _change_knowledge(
    action: str,
    file: Path,
    target: Path | str,
    output: Path,
    sign: Path | None,
    signer: str | None,
    key: Path | None,
    debug: bool = False,
    batch_size: int = 0,
    gpu_layers: int | None = None,
    threads: int | None = None,
) -> None:
    from tomefile.knowledge import add_knowledge, remove_knowledge

    embed_server: LlamaServer | None = None
    try:
        if action == "add":
            prepared = prepare(
                file,
                cache_root=_cache_root(),
                config_root=_config_root(),
                require_signature=False,
                llm=None,
                require_chat=False,
                key=None if key is None else load_key(key),
            )
            embed_server = LlamaServer(prepared.embed_path, embeddings=True, ngl=gpu_layers, threads=threads)
            embed_server.start()
            worker = _ServerEmbedder(embed_server)
            assert isinstance(target, Path)
            revision = add_knowledge(
                file,
                target,
                output,
                embed=worker,
                sign_key=sign,
                signer=signer,
                config_root=_config_root(),
                key=None if key is None else load_key(key),
                trace=debug,
                batch_size=batch_size,
            )
        else:
            revision = remove_knowledge(
                file,
                str(target),
                output,
                sign_key=sign,
                signer=signer,
                config_root=_config_root(),
                key=None if key is None else load_key(key),
                trace=debug,
            )
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    finally:
        if embed_server is not None:
            embed_server.stop()
    typer.echo(f"{output} revision {revision}")


@app.command()
def merge(
    left: Path = typer.Argument(..., exists=True, dir_okay=False),
    right: Path = typer.Argument(..., exists=True, dir_okay=False),
    package_id: str = typer.Option(..., "--id"),
    output: Path = typer.Option(..., "--output"),
    name: str | None = typer.Option(None, "--name"),
    prefix_left: str = typer.Option("", "--prefix-left"),
    prefix_right: str = typer.Option("", "--prefix-right"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
    signer: str | None = typer.Option(None, "--signer"),
) -> None:
    """Merge two .tome files that share the same embedder."""
    from tomefile.merge import merge_tomes

    try:
        merge_tomes(
            left,
            right,
            output,
            package_id=package_id,
            name=name,
            prefix_left=prefix_left,
            prefix_right=prefix_right,
            key=None if key is None else load_key(key),
            sign_key=sign,
            signer=signer,
            config_root=_config_root(),
        )
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)
    typer.echo(str(output))


@app.command()
def inspect(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    chunks: bool = typer.Option(False, "--chunks"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
) -> None:
    """Print stats for a .tome."""
    from tomefile.inspecting import inspect_archive

    try:
        from tomefile.term import pretty

        typer.echo(
            inspect_archive(
                file,
                chunks=chunks,
                key=None if key is None else load_key(key),
                styled=pretty(),
            )
        )
    except TomeError as exc:
        _fail(exc)
    except Exception as exc:
        _fail(exc)


@app.command()
def studio(
    port: int | None = typer.Option(None, "--port"),
) -> None:
    """Open the local builder and inspector."""
    from tomefile.runtime import choose_port
    from tomefile.studio import create_studio_app
    from tomefile.term import ready

    bind = choose_port(port, default=8090)
    typer.echo(ready(f"http://127.0.0.1:{bind}/"))
    uvicorn.run(
        create_studio_app(_cache_root(), _config_root()),
        host="127.0.0.1",
        port=bind,
        log_level="info",
    )


@app.command()
def serve(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    llm: Path | None = typer.Option(None, "--llm", exists=True, dir_okay=False),
    port: int | None = typer.Option(None, "--port"),
    gpu_layers: int | None = typer.Option(None, "--gpu-layers", "-ngl"),
    threads: int | None = typer.Option(None, "--threads", "-t"),
    require_signature: bool = typer.Option(False, "--require-signature"),
    graph: bool = typer.Option(False, "--graph"),
    hybrid: bool = typer.Option(True, "--hybrid/--no-hybrid"),
    keyword_fields: str = typer.Option("text,source,meta", "--keyword-fields"),
    top_k: int | None = typer.Option(None, "--top-k"),
    query_prefix: str | None = typer.Option(None, "--query-prefix"),
    reranker: Path | None = typer.Option(None, "--reranker", exists=True, dir_okay=False),
    rerank_candidates: int | None = typer.Option(None, "--rerank-candidates"),
    key: Path | None = typer.Option(None, "--key", exists=True, dir_okay=False),
    system_prompt: str | None = typer.Option(None, "--system-prompt"),
    temperature: float | None = typer.Option(None, "--temperature"),
    max_tokens: int | None = typer.Option(None, "--max-tokens"),
    top_p: float | None = typer.Option(None, "--top-p"),
    min_p: float | None = typer.Option(None, "--min-p"),
    sample_top_k: int | None = typer.Option(None, "--sample-top-k"),
    seed: int | None = typer.Option(None, "--seed"),
    repeat_penalty: float | None = typer.Option(None, "--repeat-penalty"),
    presence_penalty: float | None = typer.Option(None, "--presence-penalty"),
    frequency_penalty: float | None = typer.Option(None, "--frequency-penalty"),
    min_score: float | None = typer.Option(None, "--min-score"),
    ctx_size: int | None = typer.Option(None, "--ctx-size"),
    ui: bool = typer.Option(True, "--ui/--no-ui"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    """Serve a .tome on an OpenAI-compatible local port."""
    from tomefile.gateway import create_app

    if system_prompt is not None:
        try:
            from tomefile.manifest import require_system_prompt

            require_system_prompt(system_prompt, "serve the .tome")
        except TomeError as exc:
            _fail(exc)
    try:
        from tomefile.metadata import parse_keyword_fields

        search_fields = parse_keyword_fields(keyword_fields)
    except TomeError as exc:
        _fail(exc)
    embed_server: LlamaServer | None = None
    chat_server: LlamaServer | None = None
    rerank_server: LlamaServer | None = None
    try:
        prepared = prepare(
            file,
            cache_root=_cache_root(),
            config_root=_config_root(),
            require_signature=require_signature,
            llm=llm,
            reranker=reranker,
            key=None if key is None else load_key(key),
        )
        if top_k is not None:
            if top_k < 1:
                raise tome_error(
                    "serve the .tome",
                    "--top-k must be an integer >= 1",
                    "--top-k 1 or higher",
                    "serve returns this many chunks to the chat model",
                )
            prepared.manifest.retrieve_top_k = top_k
        if query_prefix is not None:
            prepared.manifest.query_prefix = query_prefix
        if system_prompt is not None:
            prepared.manifest.system_prompt = system_prompt
        if rerank_candidates is not None:
            if rerank_candidates < 1:
                raise tome_error(
                    "serve the .tome",
                    "--rerank-candidates must be an integer >= 1",
                    "--rerank-candidates 1 or higher",
                    "the reranker first scores this many vector hits",
                )
            prepared.manifest.retrieve_candidates = rerank_candidates
        from tomefile.sampling import cli_sampling

        sampling = cli_sampling(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            min_p=min_p,
            sample_top_k=sample_top_k,
            seed=seed,
            repeat_penalty=repeat_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        from tomefile.database import chunk_count

        rag_on = chunk_count(prepared.db_path) > 0
        if not rag_on:
            from tomefile.term import warn

            warn("this .tome has no knowledge. RAG is off. Answers come from the base chat model only.")
        if rag_on:
            embed_server = LlamaServer(
                prepared.embed_path,
                embeddings=True,
                ngl=gpu_layers,
                threads=threads,
            )
            embed_server.start()
        rerank_fn = None
        if rag_on and prepared.rerank_path is not None:
            rerank_server = LlamaServer(
                prepared.rerank_path,
                embeddings=False,
                rerank=True,
                ngl=gpu_layers,
                threads=threads,
            )
            rerank_server.start()
            rerank_fn = rerank_server.rerank_documents
        assert prepared.chat_path is not None
        from tomefile.prompting import DEFAULT_CTX_SIZE, DEFAULT_MIN_SCORE

        chat_ctx = DEFAULT_CTX_SIZE if ctx_size is None else ctx_size
        if chat_ctx < 512:
            raise tome_error(
                "serve the .tome",
                "--ctx-size must be an integer >= 512",
                "--ctx-size 512 or higher",
                "the chat worker needs room for the prompt and the answer",
            )
        chat_server = LlamaServer(
            prepared.chat_path,
            embeddings=False,
            ngl=gpu_layers,
            threads=threads,
            ctx_size=chat_ctx,
        )
        chat_server.start()
        upstream = HttpUpstream(
            f"{chat_server.base_url}/v1/chat/completions",
            prepared.manifest.name,
            server=chat_server,
        )
        score_floor = min_score
        if score_floor is None and rerank_fn is not None:
            score_floor = DEFAULT_MIN_SCORE
        if graph:
            from tomefile.database import has_graph

            if not has_graph(prepared.db_path):
                from tomefile.term import warn

                warn("--graph set but this file has no graph tables; using vectors")
        if hybrid:
            from tomefile.database import has_fts

            if not has_fts(prepared.db_path):
                from tomefile.term import warn

                warn("this file has no keyword index; using vectors")
                hybrid = False
        if debug:
            from tomefile.debug import serve_ready

            serve_ready(
                file=str(file),
                package_id=prepared.manifest.id,
                revision=prepared.manifest.revision,
                embed_id=prepared.manifest.embedding_id,
                dimensions=prepared.manifest.dimensions,
                query_prefix=prepared.manifest.query_prefix,
                top_k=prepared.manifest.retrieve_top_k,
                rerank=rerank_fn is not None,
                candidates=prepared.manifest.retrieve_candidates,
                graph=graph,
                hybrid=hybrid,
                sampling=sampling,
            )
        gateway = create_app(
            prepared.manifest,
            prepared.db_path,
            _rag_off_embed if embed_server is None else embed_server.embed,
            upstream.complete,
            upstream.stream,
            use_graph=graph,
            use_hybrid=hybrid,
            keyword_fields=search_fields,
            rerank=rerank_fn,
            trace=debug,
            ui=ui,
            sampling=sampling,
            min_score=score_floor,
            ctx_size=chat_ctx,
        )
        bind = choose_port(port)
    except TomeError as exc:
        _stop_servers(chat_server, rerank_server, embed_server)
        _fail(exc)
    except Exception as exc:
        _stop_servers(chat_server, rerank_server, embed_server)
        _fail(exc)
    from tomefile.term import ready

    def stop_workers() -> None:
        _stop_servers(chat_server, rerank_server, embed_server)

    atexit.register(stop_workers)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            stop_workers()

    gateway.router.lifespan_context = lifespan

    if ui:
        typer.echo(ready(f"http://127.0.0.1:{bind}/"))
    typer.echo(ready(f"http://127.0.0.1:{bind}/v1"))
    try:
        uvicorn.run(gateway, host="127.0.0.1", port=bind, log_level="info")
    finally:
        stop_workers()
