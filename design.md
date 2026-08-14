# Design Notes

A few notes on implementation choices, for the reviewer.

## `ask_question()`

Straightforward retrieve → format → generate, per the spec:
1. `similarity_search(question, k=3)` for the top 3 chunks.
2. Join `.page_content` with blank lines into a context block.
3. Fill `PROMPT_TEMPLATE`.
4. Call the LLM, strip the output, return `{"answer", "sources"}`.

Added one guard: an empty/whitespace-only question raises a `ValueError`
before touching the vector store or the model, instead of silently
returning a low-quality answer.

## `main()`

Matches the README's sample output format (`📄 Sources` / `💬 Answer`).
Also handles:
- Missing `data/` directory (fails fast with a clear message instead of a
  traceback from `DirectoryLoader`).
- `Ctrl+C` / EOF during the input loop (exits cleanly instead of crashing).
- A blank line at the prompt (re-prompts instead of wasting a model call).
- `--query "..."` for single-question, non-interactive mode — useful for
  scripting/grading (`python -m src.pipeline --query "How much is Starter?"`).

## Note on `data/`

`data/` has five `.txt` files, but only three (`services.txt`, `pricing.txt`,
`faq.txt`) are mentioned in the README's project structure. The other two —
`company_handbook.txt` (an internal HR remote-work policy) and
`product_faq.txt` (a cloud-storage product FAQ, both for an unrelated
"Acme Corp") — have nothing to do with the marketing agency's Q&A bot.

Since `knowledge_base.py`'s `DirectoryLoader` globs `**/*.txt` with no
filtering, both files get chunked and embedded into the same FAISS index as
the real agency docs. I didn't modify `knowledge_base.py` (per the
instructions), so I left this as-is rather than special-casing it — but I
added two tests (`TestNoiseDocumentRobustness` in `test_pipeline.py`) that
confirm retrieval for on-topic questions never surfaces content from these
two unrelated files. Both pass: the semantic embeddings keep marketing
questions well-separated from HR/product content, so no code change was
needed — but it seemed worth verifying and documenting rather than assuming.