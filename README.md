# Tomefile

**Local RAG in a single file.**

Build the index once. Open the `.tome` on `localhost`. Ask questions in the browser, or from any OpenAI client.

A `.tome` holds the chunks, the vectors, and the embedder. Answers cite the source files.

Tomefile does not invent a new RAG stack. It ties together pieces that already work: chunking, embeddings, a local vector index, and a chat model. A typical RAG setup is a pile of services. Putting knowledge into the model itself is hard, and retraining or swapping that model is expensive. Here the knowledge stays in a file. You can rebuild the file without touching the model.

Site: [tomefile.com](https://tomefile.com).

## Install

```bash
pip install tomefile
tomefile doctor
```

On a fresh Ubuntu machine, install the Python and build packages first:

```bash
sudo apt-get install -y python3-venv python3-pip python3-dev g++ cmake git
```

`build`, `serve`, and `add` also need `llama.cpp`:

```bash
tomefile install-llama
```

On NVIDIA, install the CUDA toolkit so `nvcc` is on PATH, then pass `--cuda`. Homebrew works too: `brew install llama.cpp`.

## Quick start

Put your `.txt` and `.md` files in a folder, then build one file:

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

Open it:

```bash
tomefile serve handbook.tome
```

The chat is at [http://localhost:8080/](http://localhost:8080/). The OpenAI API is at [http://localhost:8080/v1](http://localhost:8080/v1).

That is the whole path: documents in, one `.tome` out, questions on `localhost`. ✨

## Ask from a script

```bash
curl -N -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"stream":true,"messages":[{"role":"user","content":"What is the leave policy?"}]}'
```

`stream: true` returns tokens as they are generated. Omit it to wait for the full JSON answer.

If the file has no chat model, pass `--llm chat.gguf` to `serve`. Point Open WebUI, Continue, or any OpenAI client at `http://localhost:8080/v1`.

## Then add what you need

The first build stays small. These commands come later, when the file is already useful.

```bash
tomefile inspect handbook.tome
tomefile studio
tomefile add handbook.tome ./docs/new.md --output handbook.tome
tomefile remove handbook.tome docs/new.md --output handbook.tome
tomefile merge hr.tome docs.tome --id com.example.all --output all.tome
```

`studio` opens a local builder, merger, and inspector at [http://localhost:8090/](http://localhost:8090/).

## Document metadata

A plain `.md` or `.txt` file still builds. Metadata is optional.

When a document needs a title, author, page, client, or version, put those fields in YAML front matter at the top of a `.md` file:

```md
---
title: Pride and Prejudice
author: Jane Austen
page: 12
---

It is a truth universally acknowledged...
```

For `.txt`, or when the body should stay untouched, write a sidecar JSON file next to the document:

```text
docs/contract.txt
docs/contract.txt.meta.json
```

```json
{"title": "Supplier contract", "client": "Northstar", "version": "2026-11"}
```

`build` and `add` read those fields. They stay out of the chunk text and out of the embedding. `serve` prints them in the chunk header, and the API returns them in `tomefile.sources`. Hybrid search can find a chunk by title even when the passage itself does not repeat that title.

```bash
tomefile serve handbook.tome --keyword-fields text,source,meta
tomefile serve handbook.tome --keyword-fields meta
```

`--keyword-fields` chooses where keyword search looks. The default is `text,source,meta`.

Keys must start with a letter and use letters, digits, `_`, or `-`. Values are strings, numbers, or booleans. Front matter wins over a sidecar when both exist.

<details>
<summary>Build options</summary>

Use these flags when the default chunking, prefixes, or packed models are not enough.

```bash
tomefile build ./docs \
  --id com.example.handbook \
  --embedder ./embed.gguf \
  --embedder-id intfloat/multilingual-e5-small \
  --embedder-license mit \
  --embed-model \
  --query-prefix "query: " \
  --passage-prefix "passage: " \
  --system-prompt $'Use only the context. Answer the question directly.\nIf the answer is not in the context, say that the documents do not contain this information.\n\nContext:\n{context}\n\nQuestion: {query}' \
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
tomefile serve handbook.tome --temperature 0
tomefile serve handbook.tome --no-hybrid
tomefile serve handbook.tome --keyword-fields text,source
tomefile serve handbook.tome --keyword-fields meta
tomefile serve handbook.tome --top-k 8 --min-score -8
tomefile serve handbook.tome --require-signature --key company.key
tomefile serve handbook.tome --no-ui
```

`serve` listens on `localhost` only. The chat UI is at `/`. `--no-ui` turns the chat page off and leaves `/api/status` and `/v1` available. `-ngl` and `-t` go to every `llama-server` worker.

Hybrid search is on by default when the file has a keyword index. It fuses vector search with keyword search for exact codes, names, and identifiers. Pass `--no-hybrid` to use vectors only.

`--keyword-fields` chooses where keyword search looks. The default is `text,source,meta`. Use `text,source` to ignore metadata, or `meta` to search only document metadata such as a book title.

`--temperature`, `--max-tokens`, and `--top-p` set chat sampling. The request can override them. `--min-score` drops weak reranker hits. It has no effect without a reranker. If every hit is below the floor, `serve` tells the model that the documents do not contain the answer. `--ctx-size` sets the chat context window.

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

## FAQ

<details>
<summary>Why does this library exist?</summary>

Current RAG setups often mean a document store, an embedder, a vector database, a reranker, and a chat server, each with its own config. Tomefile keeps that path in one local file and one `serve` command.

The other hard path is baking knowledge into the model. That is slow to update and expensive to redo. A `.tome` can be rebuilt when the documents change. The chat model can stay the same.

</details>

<details>
<summary>Why only Markdown and TXT?</summary>

`.md` and `.txt` are already text. `build` can chunk them without guessing encodings, layouts, or OCR.

PDF, Word, HTML, and scans need extraction. That is a separate document service: parsers, OCR, tables, headers, and failure cases. Putting it inside Tomefile would make the tool heavy and hide extraction errors inside the index. Extract first, write `.md` or `.txt`, then build.

</details>

<details>
<summary>How does it work with images?</summary>

Tomefile does not look at pixels. If a Markdown file describes an image, the description is what gets indexed.

```md
![Office printer on floor 3, badge reader on the right](printer.png "Printer")
```

The alt text and title become a chunk. A question about the printer can retrieve that description. The PNG itself is ignored. If the image has no description, there is nothing to search.

</details>

<details>
<summary>Can I leave later if Tomefile is not a fit?</summary>

Yes. The `.tome` is a ZIP with a SQLite database inside. You can take the chunks, the vectors, and the embedder identity and build another stack: another database, another server, another UI. You do not have to keep `tomefile serve`.

Use the same embedder that built the vectors. A different model with the same vector size will retrieve the wrong chunks.

</details>

<details>
<summary>Does the second machine rebuild the index?</summary>

No. Copy the `.tome` and run `serve`. The second machine opens the file. It does not chunk or embed the documents again.

If the embedder is packed with `--embed-model`, that machine can open the file alone. If the embedder is only referenced by hash, it must already be in the local model cache.

</details>

<details>
<summary>Does anything leave the machine?</summary>

`serve` listens on `localhost` only. Questions, chunks, and answers stay on that machine unless you put a proxy in front of it.

</details>

<details>
<summary>What if the file has no documents?</summary>

An empty input directory writes a model-only `.tome`. `serve` starts only the chat model. There is no retrieval and no citation list.

</details>

<details>
<summary>How do I update the knowledge?</summary>

`add` inserts or replaces documents. `remove` drops one indexed document. Both bump the package `revision`. Unchanged chunks keep their stored vectors. You do not rebuild the whole corpus unless you want to.

`add` also reads front matter and sidecar metadata from the new files.

</details>

<details>
<summary>Is the knowledge secret?</summary>

Not by default. Chunk text is readable from the file. `--key` encrypts the knowledge database. The key is not stored in the `.tome`. Signing is a different check: it tells you who published the file, not that the text is hidden.

</details>

<details>
<summary>Why cite sources?</summary>

The answer is only as good as the chunks that were retrieved. The chat UI and the API return the source path, character offsets, the chunk text, and any document metadata, so you can see where a fact came from.

</details>

<details>
<summary>What is hybrid search?</summary>

Vector search finds nearby meaning. It can miss an exact code, EIK, IBAN, or door number. Hybrid search also runs keyword search and merges the two lists. It is on by default when the file has a keyword index. Pass `--no-hybrid` to use vectors only.

`--keyword-fields` chooses the keyword fields: `text`, `source`, `meta`, or a comma-separated list. The default is `text,source,meta`.

</details>

<details>
<summary>Do I need a special document format?</summary>

No. UTF-8 `.md` and `.txt` files build as they are.

Front matter and sidecar metadata are optional. Front matter is the usual Markdown header between `---` lines. Use it when the model should see a title, page, client, or other document fields that are not part of the passage itself.

</details>

## Notes

Chunk text is readable unless the file was built with `--key`. Use the embedder named in the file. A different model with the same vector size will retrieve the wrong chunks.

License: MIT.

