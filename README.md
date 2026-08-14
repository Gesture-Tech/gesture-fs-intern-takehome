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

Good luck! 🚀

---
---

# 📌 My Submission

> Everything above this line is the original assignment. Everything below is
> what I added.

## What I implemented

- **`ask_question()`** — retrieves the top 3 chunks via `similarity_search`,
  joins their `page_content` into a context block, fills `PROMPT_TEMPLATE`,
  calls the LLM, and returns `{"answer", "sources"}`. Raises a `ValueError`
  on an empty/whitespace-only question before touching the model.
- **`main()`** — builds the KB, loads the LLM, then runs an interactive loop
  matching the README's sample output (`📄 Sources` / `💬 Answer`). Exits
  cleanly on `quit`, `Ctrl+C`, or EOF.

## Where I went beyond the 2 TODOs

| Area | What I added |
|---|---|
| CLI | `--query "..."` flag for single-question, non-interactive mode — e.g. `python -m src.pipeline --query "How much is Starter?"` |
| Error handling | Empty questions, a missing `data/` directory, and `Ctrl+C`/EOF during input all fail gracefully instead of throwing a raw traceback |
| Type hints | Full type hints on `get_llm`, `ask_question`, and the internal `_print_result` helper |
| Tests | Added `TestErrorHandling` (empty/whitespace questions raise `ValueError`) and `TestNoiseDocumentRobustness` (see below) on top of the provided test suite |
| Docs | This section + `DESIGN_NOTES.md`, explaining *why*, not just *what* |

## A finding worth flagging: `data/` has undocumented files

`data/` contains **5** `.txt` files, but the project structure above only
lists 3 (`services.txt`, `pricing.txt`, `faq.txt`). The other two —
`company_handbook.txt` (an HR remote-work policy) and `product_faq.txt` (a
cloud-storage product FAQ) — belong to an unrelated "Acme Corp" and have
nothing to do with this marketing agency.

Because `knowledge_base.py`'s `DirectoryLoader` globs `**/*.txt` with no
filtering, both files get chunked and embedded into the same FAISS index as
the real agency docs. I left `knowledge_base.py` untouched per the
instructions, but added `TestNoiseDocumentRobustness` to **verify** —
rather than assume — that on-topic questions never retrieve HR/product
content as a source. Both tests pass: the embeddings keep the topics well
separated, so no code change was needed, but it seemed important to check
and document rather than get lucky silently.

## How it works

```mermaid
flowchart TD
    A["User types a question\n(interactive loop or --query flag)"] --> B{"Question empty?"}
    B -- "yes" --> B1["Raise ValueError\nre-prompt user"]
    B -- "no" --> C["vector_store.similarity_search(question, k=3)"]

    subgraph KB["Knowledge base (pre-built, unmodified)"]
        D1["data/services.txt"] --> D5["DirectoryLoader\n+ RecursiveCharacterTextSplitter"]
        D2["data/pricing.txt"] --> D5
        D3["data/faq.txt"] --> D5
        D4["company_handbook.txt / product_faq.txt\n(unrelated noise files)"] --> D5
        D5 --> D6["HuggingFace embeddings\n(all-MiniLM-L6-v2)"]
        D6 --> D7[("FAISS vector store")]
    end

    D7 -.->|searched by| C
    C --> E["Top 3 chunks returned\n(noise files empirically excluded —\nsee TestNoiseDocumentRobustness)"]
    E --> F["Join chunks into a\ncontext string"]
    F --> G["Fill PROMPT_TEMPLATE\nwith context + question"]
    G --> H["flan-t5-base generates\nan answer"]
    H --> I["Return {answer, sources}"]
    I --> J["Print 📄 Sources\n+ 💬 Answer"]
```

## Running it

```bash
pytest tests/ -v                                    # full suite
python -m src.pipeline                               # interactive mode
python -m src.pipeline --query "Do you offer SEO?"    # single-question mode
```