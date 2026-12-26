# Tomefile

A local RAG index you pack **into one file**.

Fine-tuning a small model on your knowledgebase will not make it remember them. Retrieval will. Most RAG still calls a remote store, an embeddings API, and a set of tools. A `.tome` is the other shape: chunks, vectors, and the embedding model in one archive you open on `127.0.0.1`.

Build the index once. Hand someone the file.

- **`.tome`** — documents already chunked and embedded, plus the embedder. `build` can also pack the chat model and a reranker into the same file. Checksums on every member. Optional Ed25519 signature.
- **`tomefile serve`** — OpenAI-compatible `/v1/chat/completions` on the loopback interface. Answers cite source files and character offsets. If the file has no chat model, pass `--llm`.

Chunk text is plaintext SQLite; this is not a way to hide a corpus. Vector search uses the embedder named in the file. A different model with the same vector size will retrieve the wrong neighbours.

Site: [tomefile.com](https://tomefile.com).
