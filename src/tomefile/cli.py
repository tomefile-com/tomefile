from __future__ import annotations

import sys
from pathlib import Path

import typer
import uvicorn

from tomefile import __version__
from tomefile.errors import TomeError
from tomefile.opening import prepare
from tomefile.runtime import HttpUpstream, LlamaServer, check_ollama, choose_port

app = typer.Typer(no_args_is_help=True, add_completion=False)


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


def _cache_root() -> Path:
    return Path.home() / ".cache" / "tomefile"


def _config_root() -> Path:
    return Path.home() / ".config" / "tomefile"


class _LazyEmbedder:
    # llama-server starts on the first embed(), so flag errors fail first
    def __init__(self, model: Path) -> None:
        self.model = model
        self.server: LlamaServer | None = None

    def __call__(self, text: str) -> list[float]:
        if self.server is None:
            self.server = LlamaServer(self.model, embeddings=True)
            self.server.start()
        return self.server.embed(text)

    def stop(self) -> None:
        if self.server is not None:
            self.server.stop()


def _fail(exc: TomeError) -> None:
    typer.echo(str(exc), err=True)
    raise typer.Exit(code=1)


@app.command()
def build(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True),
    package_id: str = typer.Option(..., "--id"),
    revision: int = typer.Option(..., "--revision"),
    model: Path = typer.Option(..., "--model", exists=True, dir_okay=False),
    embed_id: str = typer.Option(..., "--embed-id"),
    embed_license: str = typer.Option(..., "--embed-license"),
    output: Path = typer.Option(..., "--output"),
    name: str | None = typer.Option(None, "--name"),
    knowledge_license: str = typer.Option("internal", "--knowledge-license"),
    knowledge_commercial: bool = typer.Option(False, "--knowledge-commercial"),
    knowledge_redistribute: bool = typer.Option(False, "--knowledge-redistribute"),
    no_attribution: bool = typer.Option(False, "--no-attribution"),
    no_redistribute_embed: bool = typer.Option(False, "--no-redistribute-embed"),
    embed_model: bool = typer.Option(False, "--embed-model"),
    recommended_llm: str = typer.Option("", "--recommended-llm"),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
    signer: str | None = typer.Option(None, "--signer"),
) -> None:
    """Chunk documents, embed them, and write a .tome archive."""
    from tomefile.build import build_tome

    embedder = _LazyEmbedder(model)
    try:
        build_tome(
            input_dir,
            output,
            package_id=package_id,
            revision=revision,
            model=model,
            embed_id=embed_id,
            embed_license_name=embed_license,
            embed=embedder,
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
        )
    except TomeError as exc:
        _fail(exc)
    finally:
        embedder.stop()
    typer.echo(str(output))


@app.command()
def pack(
    source: Path = typer.Argument(..., exists=True, dir_okay=False),
    llm: str = typer.Option(..., "--llm"),
    chat_license: str = typer.Option(..., "--chat-license"),
    output: Path = typer.Option(..., "--output"),
    chat_commercial: bool = typer.Option(False, "--chat-commercial"),
    embed: bool = typer.Option(False, "--embed"),
    redistributable: bool = typer.Option(False, "--redistributable"),
    sign: Path | None = typer.Option(None, "--sign", exists=True, dir_okay=False),
    signer: str | None = typer.Option(None, "--signer"),
) -> None:
    """Add a chat model reference to a .tome and write a .tbox."""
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
            sign_key=sign,
            signer=signer,
        )
    except TomeError as exc:
        _fail(exc)
    typer.echo(str(output))


@app.command()
def graph(
    source: Path = typer.Argument(..., exists=True, dir_okay=False),
    graph_input: Path = typer.Option(..., "--input", exists=True, dir_okay=False),
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Write graph tables into a .tome or .tbox."""
    from tomefile.graph import install_graph

    try:
        install_graph(source, graph_input, output, _config_root())
    except TomeError as exc:
        _fail(exc)
    typer.echo(str(output))


@app.command()
def inspect(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    chunks: bool = typer.Option(False, "--chunks"),
) -> None:
    """Print stats for a .tome or .tbox."""
    from tomefile.inspecting import inspect_archive

    try:
        typer.echo(inspect_archive(file, chunks=chunks))
    except TomeError as exc:
        _fail(exc)


@app.command()
def serve(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    llm: Path | None = typer.Option(None, "--llm", exists=True, dir_okay=False),
    engine: str = typer.Option("internal", "--engine"),
    ollama_model: str | None = typer.Option(None, "--ollama-model"),
    port: int | None = typer.Option(None, "--port"),
    gpu_layers: int | None = typer.Option(None, "--gpu-layers", "-ngl"),
    threads: int | None = typer.Option(None, "--threads", "-t"),
    require_signature: bool = typer.Option(False, "--require-signature"),
    graph: bool = typer.Option(False, "--graph"),
) -> None:
    """Serve a .tome or .tbox on an OpenAI-compatible local port."""
    from tomefile.gateway import create_app

    embed_server: LlamaServer | None = None
    chat_server: LlamaServer | None = None
    try:
        prepared = prepare(
            file,
            cache_root=_cache_root(),
            config_root=_config_root(),
            require_signature=require_signature,
            llm=llm,
            engine=engine,
        )
        embed_server = LlamaServer(prepared.embed_path, embeddings=True)
        embed_server.start()
        if engine == "ollama":
            if not ollama_model:
                raise TomeError("--ollama-model is required when --engine is ollama")
            check_ollama()
            upstream = HttpUpstream("http://127.0.0.1:11434/v1/chat/completions", ollama_model)
        else:
            if ollama_model:
                raise TomeError("--ollama-model is only used with --engine ollama")
            assert prepared.chat_path is not None
            chat_server = LlamaServer(
                prepared.chat_path,
                embeddings=False,
                ngl=gpu_layers,
                threads=threads,
            )
            chat_server.start()
            upstream = HttpUpstream(
                f"{chat_server.base_url}/v1/chat/completions",
                prepared.manifest.name,
            )
        if graph:
            from tomefile.database import has_graph

            if not has_graph(prepared.db_path):
                print(
                    "warning: --graph set but this file has no graph tables; using vectors",
                    file=sys.stderr,
                )
        gateway = create_app(
            prepared.manifest,
            prepared.db_path,
            embed_server.embed,
            upstream.complete,
            upstream.stream,
            use_graph=graph,
        )
        bind = choose_port(port)
    except TomeError as exc:
        if embed_server is not None:
            embed_server.stop()
        if chat_server is not None:
            chat_server.stop()
        _fail(exc)
    typer.echo(f"http://127.0.0.1:{bind}/v1")
    try:
        uvicorn.run(gateway, host="127.0.0.1", port=bind, log_level="info")
    finally:
        if chat_server is not None:
            chat_server.stop()
        if embed_server is not None:
            embed_server.stop()
