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
python -m src.pipeline                           # interactive session
python -m src.pipeline -q "How much is Growth?"  # single question, then exit
python -m src.pipeline -k 5                      # retrieve 5 passages instead of 3
python -m src.pipeline --data-dir ./data         # point at a different corpus
```

### Layout

`knowledge_base.py` is untouched, as required. The work is split in three:

- `pipeline.py` - prompt assembly, generation, CLI wiring
- `retrieval.py` - post-retrieval processing (see below)
- `ui.py` - all terminal rendering, kept out of the pipeline so the RAG
  logic stays readable

### What plain top-k retrieval gets wrong here

Four problems, all measured against this corpus rather than assumed.

**1. A quarter of the chunks are fragments.** `chunk_size=500` splits any
section longer than that on a single newline, which strands the heading
from its body. Nine of the thirty-eight chunks are fragments:

```
[14] pricing.txt    31c  'GROWTH PACKAGE — $5,500/month'
[16] pricing.txt    36c  'ENTERPRISE PACKAGE — $12,000/month'
[28] services.txt   23c  'SOCIAL MEDIA MANAGEMENT'
[33] services.txt  109c  'positions but we do guarantee...'
```

They retrieve *well* - a heading embeds close to a question about it - and
then occupy a context slot carrying no answer. Asking what the Growth
package includes filled two of three slots with bare headings, so the
question was unanswerable from the context it was given. Only the Starter
package survives chunking intact, which is the one package the provided
tests happen to assert on.

**2. The corpus holds two unrelated companies.** Three documents belong to
the marketing agency; `company_handbook.txt` and `product_faq.txt` belong
to "Acme Corp" and cover HR policy and a SaaS product. The overlap is
semantic, not incidental - "Enterprise", "dedicated account manager" and
"priority support" all appear on both sides with different numbers. A
question about cancelling a contract pulled in the PTO policy.

**3. The prompt's guardrail could never fire.** The template says to answer
"I don't have enough information" when the context lacks the answer, but
`similarity_search` returns k chunks regardless of relevance, so the
context was never empty.

**4. Latent prompt truncation.** `get_llm` truncates at 512 tokens and the
template puts the question *after* the context, so a large enough context
silently drops the question and the model answers something it never saw.
Safe at k=3 today (191-274 tokens), unsafe as soon as `--top-k` is raised.

### What `retrieval.py` does about it

```
search wide (k*4) -> gate -> expand -> dedupe -> budget -> take k
```

- **gate** drops hits that are not competitive with the best match, and
  drops everything when even the best match is too far away. That is what
  makes problem 3's guardrail reachable.
- **expand** re-reads the source document and returns the paragraph the
  chunk was cut from - retrieve on the small chunk where the embedding is
  sharp, hand the model the whole paragraph. This is what fixes problem 1.
- **dedupe** collapses passages that expanded to the same paragraph, or
  that are contained in one already kept, freeing context slots.
- **budget** caps context characters so the prompt stays inside the token
  window regardless of k.

**Thresholds are calibrated, not guessed.** FAISS returns L2 distance here
(lower is better). Across 23 sampled queries:

| set | n | best-distance range |
| --- | --- | --- |
| in-corpus (must return sources) | 15 | 0.435 - 1.199 |
| out-of-corpus (should return none) | 8 | 1.654 - 1.894 |

The two sets do not overlap, so the absolute floor is the midpoint of the
gap, 1.43.

The relative ratio was then swept over 30 queries, trading result sets that
mix the two companies against queries whose answering paragraph gets cut:

| ratio | mixed result sets | lost answer paragraphs |
| --- | --- | --- |
| 1.15 | 0 | 2 |
| **1.20** | **1** | **1** |
| 1.60 | 5 | 1 |

One query ("Is there a setup fee?") misses its paragraph at every ratio, so
that miss is a ranking limit rather than something the gate introduces.
1.20 is the knee: it removes four of the five mixed sets for free.

Measured effect on the real corpus:

| question | before | after |
| --- | --- | --- |
| what is included in Growth | 2 of 3 passages are fragments | 1 full paragraph |
| what is included in Enterprise | 1 fragment + 1 Acme passage | 1 agency paragraph |
| can I cancel early | 1 fragment + PTO policy | 1 exact paragraph |
| what is the capital of France | 3 fragments returned | nothing; guardrail fires |

Returning one strong passage instead of three weak ones is the intended
outcome, not a regression: the single passage contains the answer, the
three did not.

### A cross-encoder reranker was tried and rejected

Distance gating left two defects: "What is your response time for support?"
still mixed the agency's 2-hour SLA with Acme's 4-hour one, and "Is there a
setup fee?" never retrieved the paragraph containing "Setup fee is $500".

Both have the same root cause - the vector store embeds question and passage
separately, so it cannot separate passages that merely share vocabulary - and
the textbook fix is a cross-encoder that reads the pair together and reranks
what the vector store found. `sentence-transformers` is already a dependency,
so `cross-encoder/ms-marco-MiniLM-L-6-v2` cost nothing but an 80MB download.

On the 36 questions the thresholds had been calibrated on, it looked
excellent: both defects fixed, and a relevance floor sitting in a gap
twenty times wider than the vector store's.

It did not survive contact with questions it had *not* been tuned on.
Re-run over 33 cases including terse keyword queries, typos, multi-part
questions and conversational phrasing:

| configuration | correct domain (of 33) | answer found (of 15) |
| --- | --- | --- |
| **distance gate alone** | **29** | **13** |
| cross-encoder gating | 25 | 13 |
| distance gate + cross-encoder ordering | 29 | 13 |

The cross-encoder *gate* is worse, because a model trained on search queries
scores conversational phrasing low: "I'm a small startup, what would you
recommend?" and "what happens if I'm unhappy with the work" both returned
nothing at all. Recalibrating did not help - once conversational questions
are in the sample, answerable and unanswerable scores overlap (worst
answerable -10.24, best unanswerable -9.30), so no floor separates them. The
"twenty times wider gap" was an artefact of a sample containing only
well-formed factual questions.

Using the cross-encoder for *ordering* only ties the distance gate exactly,
which means an 80MB model and ~90ms per question buy nothing measurable.

So it was removed. The lesson is in the sampling, not the model: a threshold
validated only on the queries it was fitted to tells you nothing.

Verification sweep over 30 in-corpus and 6 out-of-corpus questions:

```
expansion correctness   38/38 chunks expand to a paragraph containing them,
                        0 ambiguous matches
legitimate questions    30/30 still return sources (none gated to nothing)
nonsense questions      6/6 return nothing, guardrail fires
token budget            max 376 tokens across k=1..10 (limit 512)
odd inputs              empty, whitespace, 300-word, unicode, punctuation:
                        no crashes
```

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
- 46 added tests using stand-in objects for the vector store and LLM, so
  they run in milliseconds and assert what the integration tests cannot:
  that the prompt really contains the retrieved passages, that a stranded
  heading expands back into its paragraph, that expansion survives the
  encoding mojibake, that noise behind a strong match is dropped, and that
  an irrelevant corpus yields no sources at all. The provided
  `test_pipeline.py` is unmodified.

```bash
pytest tests/ -v                    # everything (56 tests)
pytest tests/ -v --ignore=tests/test_pipeline.py   # fast only, no model download
```

### Known quirk

`TextLoader` in the pre-built `knowledge_base.py` opens files without an
explicit encoding, so on Windows it decodes the UTF-8 dashes in
`data/*.txt` as cp1252 and chunk text carries mojibake (`—` arrives as
`â€"`). The brief says not to modify that file, so the decoding itself is
left alone.

In practice it no longer shows: `expand()` re-reads the source document as
UTF-8, so any passage that expands comes back clean. Matching a mojibake
chunk against its clean paragraph works because the comparison reduces
both to ASCII alphanumerics, and mojibake only ever produces non-ASCII
characters. A passage that fails to expand still shows the mojibake.

---

Good luck! 🚀
