# Tomefile

Local RAG.

Build the index once. Open the `.tome` on `localhost`.

A `.tome` holds the chunks, the vectors, and the embedder. `tomefile serve` exposes OpenAI-compatible `/v1/chat/completions`. Answers cite source files.

Site: [tomefile.com](https://tomefile.com).

## Install

```bash
pip install tomefile
tomefile doctor
```

`pip` installs the Python package. `build`, `serve`, and `add` also need `llama.cpp`:

```bash
tomefile install-llama
```

On NVIDIA, pass `--cuda`. Homebrew also works: `brew install llama.cpp`.

## Quick start

```bash
tomefile build ./docs \
  --id com.example.handbook \
  --embedder ./embed.gguf \
  --embedder-id intfloat/multilingual-e5-small \
  --embedder-license mit \
  --embed-model \
  --llm ./chat.gguf \
  --chat-license gemma \
  --output handbook.tome
```

```bash
tomefile serve handbook.tome
```

Open the chat at `http://localhost:8080/`. The OpenAI API stays at `http://localhost:8080/v1`.

```bash
curl -N -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"stream":true,"messages":[{"role":"user","content":"What is the leave policy?"}]}'
```

`stream: true` returns tokens as they are generated. Omit it to wait for the full JSON answer.

If the file has no chat model, pass `--llm chat.gguf` to `serve`. `--no-ui` serves only the API. `--port` sets the port.

Point Open WebUI, Continue, or any OpenAI client at `http://localhost:8080/v1`.

## Commands

```bash
tomefile inspect handbook.tome
tomefile studio
tomefile add handbook.tome ./docs/new.md --output handbook.tome
tomefile remove handbook.tome docs/new.md --output handbook.tome
tomefile merge hr.tome docs.tome --id com.example.all --output all.tome
```

`studio` opens a local builder, merger, and inspector at `http://localhost:8090/`.

The usual path is: build a `.tome` from documents, then serve that file so people can ask questions.

<details>
<summary>Build options</summary>

Build writes the `.tome`. Use these flags when the default chunking, prefixes, or packed models are not enough.

```bash
tomefile build ./docs \
  --id com.example.handbook \
  --embedder ./embed.gguf \
  --embedder-id intfloat/multilingual-e5-small \
  --embedder-license mit \
  --embed-model \
  --query-prefix "query: " \
  --passage-prefix "passage: " \
  --system-prompt $'Answer only from the context.\n\n{context}\n\nQuestion: {query}' \
  --llm ./chat.gguf \
  --chat-license gemma \
  --reranker ./rerank.gguf \
  --rerank-id BAAI/bge-reranker-v2-m3 \
  --rerank-license apache-2.0 \
  --output handbook.tome
```

`--embed-model` puts the embedder inside the file so another machine can open it alone.

`--system-prompt` must contain `{context}` and `{query}`.

An empty input directory writes a model-only file. `serve` then starts only the chat model.

</details>

<details>
<summary>Serve options</summary>

Serve opens a file that was already built. It starts the local chat and the OpenAI API.

```bash
tomefile serve handbook.tome --llm ./chat.gguf --port 8080 -ngl 99 -t 8
tomefile serve handbook.tome --top-k 8 --system-prompt $'Answer only from the context.\n\n{context}\n\nQuestion: {query}'
tomefile serve handbook.tome --require-signature --key company.key
tomefile serve handbook.tome --hybrid
tomefile serve handbook.tome --no-ui
```

`serve` listens on `localhost` only. The chat UI is at `/`. `--no-ui` turns it off. `-ngl` and `-t` go to every `llama-server` worker. `--hybrid` fuses vector search with keyword search for exact codes, names, and identifiers. It is off by default.

</details>

<details>
<summary>Pack, inspect, graph</summary>

Pack adds a chat model or reranker to a file that already exists. Inspect reads a file without starting a model. Graph writes optional neighbor tables used by `serve --graph`.

```bash
tomefile pack handbook.tome \
  --llm ./chat.gguf \
  --chat-license gemma \
  --embed --redistributable \
  --output handbook.tome

tomefile inspect handbook.tome
tomefile inspect handbook.tome --chunks
tomefile graph handbook.tome --input graph.json --output handbook.tome
```

</details>

<details>
<summary>Signing</summary>

Sign a file after build so a recipient can check who published it before they serve it.

```bash
tomefile sign-keygen --output publisher.pem
tomefile pubkey --sign publisher.pem
tomefile trust add --signer com.example --sign publisher.pem

tomefile build ./docs ... --sign publisher.pem --signer com.example --output handbook.tome
tomefile serve handbook.tome --require-signature
```

The recipient needs the publisher public key in the local trust store. The key inside the `.tome` is not enough by itself.

</details>

<details>
<summary>Encryption</summary>

Encrypt the knowledge database so the chunks stay locked unless the reader has the company key.

```bash
tomefile keygen --output company.key
tomefile build ./docs ... --key company.key --output handbook.tome
tomefile serve handbook.tome --key company.key
```

`--key` encrypts the knowledge database with AES-256-GCM. The key is not stored in the file. The manifest and model weights stay readable.

</details>

## Notes

Chunk text is readable unless the file was built with `--key`. Use the embedder named in the file. A different model with the same vector size will retrieve the wrong chunks.

License: MIT.
