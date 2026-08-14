# Full Stack Intern Take-Home Assignment

## 🎯 Objective

Build an **interactive Q&A chatbot** for a marketing agency using LangChain and a local LLM. A potential client can ask questions about services, pricing, and process — and get answers pulled from the agency's docs.

No API keys. No GPU. Everything runs locally.

---

## ⏱️ Time Expectation

~1-2 days

## 📋 What You'll Build

An interactive CLI where a client asks questions and gets answers:

```
> How much does the Growth package cost?

📄 Sources:
  1. GROWTH PACKAGE — $5,500/month. Best for scaling businesses...

💬 Answer: The Growth package costs $5,500 per month.

> Can I cancel early?

📄 Sources:
  1. Early termination before the minimum commitment requires...

💬 Answer: Yes, with 50% of the remaining contract value.
```

---

## 🧰 Stack

| Component    | Library / Tool                          |
| ------------ | --------------------------------------- |
| Framework    | LangChain (v0.3.x)                      |
| Embeddings   | HuggingFace (`all-MiniLM-L6-v2`, local) |
| Vector Store | FAISS (local)                           |
| LLM          | `google/flan-t5-base` (local, CPU)      |
| Testing      | pytest                                  |

---

## 🚀 Getting Started

1. **Fork** this repo to your own GitHub account
2. Clone your fork and `cd` into it
3. Set up the environment:

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

4. Run the tests (they will fail until you complete the TODOs):

```bash
pytest tests/ -v
```

> First run downloads two models (~1.2GB total). Cached after that.

---

## 📝 Your Tasks

Open `src/pipeline.py` — there are **2 TODOs**.

The document loading, chunking, embeddings, and vector store are **already built** in `knowledge_base.py`. Don't modify that file. You're building the response layer.

### TODO 1 — Implement `ask_question()`

Write a function that:

1. Searches the vector store for the 3 most relevant chunks
2. Combines their text into a context string
3. Plugs it into the provided prompt template
4. Calls the LLM and returns the answer + sources

**Hint — searching the vector store:**

```python
docs = vector_store.similarity_search("some query", k=3)
text = docs[0].page_content  # the actual text
```

**Hint — calling the LLM:**

```python
result = llm("some prompt")
answer = result[0]["generated_text"]
```

### TODO 2 — Complete the `main()` interactive loop

Write a loop that:

1. Builds the knowledge base and loads the LLM (helpers provided)
2. Takes user input
3. Calls `ask_question()` and prints the result
4. Exits on `quit`

---

## ✅ Evaluation

```bash
pytest tests/ -v
```

| Criteria                       | Weight |
| ------------------------------ | ------ |
| All tests pass                 | 40%    |
| Code clarity and structure     | 25%    |
| Correct retrieval + generation | 25%    |
| Bonus (see below)              | 10%    |

### Bonus (optional)

- Error handling (empty input, missing files)
- `--query` CLI argument for single-question mode
- Additional test cases
- Type hints

---

## 📁 Project Structure

```
langchain-intern-assignment/
├── README.md
├── requirements.txt
├── data/
│   ├── services.txt              ← agency service descriptions
│   ├── pricing.txt               ← packages and pricing
│   └── faq.txt                   ← client FAQ and process
├── src/
│   ├── __init__.py
│   ├── knowledge_base.py         ← PRE-BUILT (do not modify)
│   └── pipeline.py               ← YOUR WORK GOES HERE
└── tests/
    ├── __init__.py
    └── test_pipeline.py
```

---

## ⚠️ Troubleshooting

**`command not found: python`** — Use `python3`.

**`ModuleNotFoundError`** — Activate venv and run `pip install -r requirements.txt`.

**Slow first run** — Models download once (~1.2GB), then cached.

---

## ❓ FAQ

**Do I need an API key?** No.

**What Python version?** 3.10+

**Can I modify `knowledge_base.py`?** No.

---

## 🛠 Implementation Notes

### Running it

```bash
python -m src.pipeline                          # interactive session
python -m src.pipeline -q "How much is Growth?"  # single question, then exit
python -m src.pipeline -k 5                     # retrieve 5 chunks instead of 3
python -m src.pipeline --data-dir ./data        # point at a different corpus
```

### Layout

`knowledge_base.py` is untouched, as required. The work is split in two:

- `pipeline.py` - retrieval + generation + CLI wiring
- `ui.py` - all terminal rendering, kept out of the pipeline so the RAG
  logic stays readable

`ui.py` uses plain ANSI escapes with no extra dependencies, and degrades
on its own: colour is dropped when output is piped or `NO_COLOR` is set,
box glyphs fall back to ASCII when the console encoding cannot render
them, and the spinner becomes a static line when the terminal cannot
animate. So `python -m src.pipeline -q "..." > out.txt` produces clean
plain text.

### Beyond the two TODOs

- `ask_question()` also returns `source_files`, so each retrieved chunk
  is attributed to the document it came from. The `sources` key keeps its
  original `list[str]` shape.
- `-k/--top-k` makes the retrieval depth configurable (defaults to 3).
- Errors are handled where they are likely: missing data directory, a
  directory with no `.txt` files, empty input, `Ctrl+C` / `Ctrl+D`, and a
  failed generation (which reports and keeps the session alive). Exit
  codes are `1` for a startup failure and `2` for bad arguments.
- Type hints throughout.
- `tests/test_pipeline_unit.py` adds 18 fast tests using stand-in objects
  for the vector store and LLM, so they run in milliseconds and can
  assert what the integration tests cannot: that the prompt really
  contains the retrieved chunks, that `k` is threaded through, that
  non-retrieved chunks stay out of the prompt, and how the edge cases
  behave. The provided `test_pipeline.py` is unmodified.

```bash
pytest tests/ -v                        # everything (28 tests)
pytest tests/test_pipeline_unit.py -v   # fast tests only, no model download
```

### Known quirk

`TextLoader` in the pre-built `knowledge_base.py` opens files without an
explicit encoding, so on a Windows console it decodes the UTF-8 dashes in
`data/*.txt` using cp1252 and they render as mojibake. Fixing it properly
means passing `encoding="utf-8"` in `knowledge_base.py`, which the brief
says not to modify, so it is left alone. It does not affect retrieval or
answers, and does not occur on macOS or Linux. Running with
`python -X utf8 -m src.pipeline` sidesteps it.

---

Good luck! 🚀
