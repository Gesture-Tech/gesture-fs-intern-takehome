"""Document Q&A pipeline: retrieve relevant chunks, then answer from them only.

`get_llm()` and `PROMPT_TEMPLATE` below are the provided scaffolding. The retrieval,
prompt assembly and CLI are the implementation.

The one non-obvious constraint: `get_llm()` truncates its input at 512 tokens, and
`PROMPT_TEMPLATE` puts the question *after* the context. Overflow therefore discards the
question and the "Answer:" cue rather than the excess context — silently, with no error.
`build_context()` measures the prompt overhead with the real tokenizer and fits retrieved
chunks into what is actually left.

Usage:
    python -m src.pipeline
    python -m src.pipeline --query "How much does the Growth package cost?"
    python -m src.pipeline --retriever sections
"""

from __future__ import annotations

import argparse
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence, TypedDict

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.chunking import build_section_knowledge_base, is_section_header
from src.knowledge_base import build_knowledge_base

MODEL_NAME = "google/flan-t5-base"
MAX_INPUT_TOKENS = 512
DEFAULT_K = 3
MIN_TRIMMED_CHARS = 80
NO_CONTEXT_ANSWER = "I don't have enough information to answer that."

# `get_llm()` returns a callable, not a LangChain LLM object.
LLM = Callable[[str], list[dict[str, str]]]


class AnswerResult(TypedDict):
    """Return type of `ask_question`.

    A TypedDict rather than a dataclass on purpose: the test suite asserts
    `isinstance(result, dict)`, and a TypedDict *is* a plain dict at runtime.
    """

    answer: str
    sources: list[str]


# ──────────────────────────────────────────────
# Provided: local LLM (no API key needed)
# ──────────────────────────────────────────────
def get_llm() -> LLM:
    """Return a callable local LLM using flan-t5-base.

    Downloads ~1GB on first run, then cached.
    Usage:
        llm = get_llm()
        result = llm("What color is the sky?")
        print(result[0]["generated_text"])  # "blue"
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    def generate(prompt):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
        outputs = model.generate(**inputs, max_new_tokens=150)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return [{"generated_text": text}]

    return generate


# ──────────────────────────────────────────────
# Provided: prompt template
# ──────────────────────────────────────────────
PROMPT_TEMPLATE = """You are a helpful assistant for a marketing agency. Use the following context to answer the client's question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Client question: {question}

Answer:"""


# ──────────────────────────────────────────────
# Prompt assembly (token-budgeted)
# ──────────────────────────────────────────────
@lru_cache(maxsize=1)
def _tokenizer():
    """The same tokenizer `get_llm()` uses. Cheap after the first call (cached on disk)."""
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def count_tokens(text: str) -> int:
    """Token count as the model will see it, special tokens included."""
    return len(_tokenizer()(text)["input_ids"])


def _trim_to_fit(accepted: Sequence[str], chunk: str, budget: int) -> str:
    """Longest sentence-aligned prefix of `chunk` that still fits, or "" if none does."""
    for match in reversed(list(re.finditer(r"[.!?](?=\s|$)", chunk))):
        candidate = chunk[: match.end()].rstrip()
        if len(candidate) < MIN_TRIMMED_CHARS:
            break
        if count_tokens("\n\n".join([*accepted, candidate])) <= budget:
            return candidate
    return ""


def build_context(
    chunks: Sequence[str],
    question: str,
    max_input_tokens: int = MAX_INPUT_TOKENS,
) -> str:
    """Join as many retrieved chunks as fit in the model's input window, best-ranked first.

    The budget is measured, not guessed: the template is rendered with an empty context to
    get its true token cost for this question, and the remainder is filled greedily. A
    chunk that does not fit whole is trimmed at a sentence boundary rather than dropped.
    """
    overhead = count_tokens(PROMPT_TEMPLATE.format(context="", question=question))
    budget = max_input_tokens - overhead
    if budget <= 0:
        return ""

    accepted: list[str] = []
    for chunk in chunks:
        if count_tokens("\n\n".join([*accepted, chunk])) <= budget:
            accepted.append(chunk)
            continue
        trimmed = _trim_to_fit(accepted, chunk, budget)
        if trimmed:
            accepted.append(trimmed)
        break

    return "\n\n".join(accepted)


# ──────────────────────────────────────────────
# Retrieval + generation
# ──────────────────────────────────────────────
def ask_question(
    vector_store,
    llm: LLM,
    question: str,
    k: int = DEFAULT_K,
) -> AnswerResult:
    """Answer `question` from the `k` most relevant chunks in `vector_store`.

    Args:
        vector_store: Any store exposing `.similarity_search(query, k)` — the stock FAISS
            store from `knowledge_base.py` or the section-chunked one from `chunking.py`.
        llm: Callable from `get_llm()`.
        question: The user's question.
        k: How many chunks to retrieve.

    Returns:
        `{"answer": str, "sources": list[str]}`. `sources` is every chunk that was
        *retrieved*, which is not always every chunk that fit in the prompt — see
        `build_context`.
    """
    if not question or not question.strip():
        return {"answer": NO_CONTEXT_ANSWER, "sources": []}

    question = question.strip()
    documents = vector_store.similarity_search(question, k=k)
    sources = [document.page_content for document in documents]
    if not sources:
        return {"answer": NO_CONTEXT_ANSWER, "sources": []}

    context = build_context(sources, question)
    if not context:
        return {"answer": NO_CONTEXT_ANSWER, "sources": sources}

    result = llm(PROMPT_TEMPLATE.format(context=context, question=question))
    answer = result[0]["generated_text"].strip()
    return {"answer": answer or NO_CONTEXT_ANSWER, "sources": sources}


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def source_label(chunk: str) -> str | None:
    """`Pricing Packages › GROWTH PACKAGE` for section chunks, None for stock chunks."""
    lines = chunk.strip().splitlines()
    if not lines or not (lines[0].startswith("[") and lines[0].endswith("]")):
        return None
    label = lines[0][1:-1].strip()
    if len(lines) > 1 and is_section_header(lines[1]):
        return f"{label} › {lines[1].strip()}"
    return label


def _preview(chunk: str, width: int = 150) -> str:
    """One-line excerpt of a chunk's body, minus any citation lines."""
    lines = chunk.strip().splitlines()
    if lines and lines[0].startswith("[") and lines[0].endswith("]"):
        lines = lines[1:]
        if lines and is_section_header(lines[0]):
            lines = lines[1:]
    body = " ".join(" ".join(lines).split())
    return body if len(body) <= width else body[:width].rstrip() + "..."


def format_result(result: AnswerResult) -> str:
    """Render an answer in the format the README specifies."""
    lines = ["", "📄 Sources:"]
    if not result["sources"]:
        lines.append("  (none)")
    for index, chunk in enumerate(result["sources"], start=1):
        label = source_label(chunk)
        if label:
            lines.append(f"  {index}. {label}")
            lines.append(f"     {_preview(chunk)}")
        else:
            lines.append(f"  {index}. {_preview(chunk)}")
    lines.extend(["", f"💬 Answer: {result['answer']}", ""])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Ask questions about the agency's documents.",
    )
    parser.add_argument(
        "--query",
        "-q",
        help="Answer a single question and exit (default: interactive session).",
    )
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parent.parent / "data"),
        help="Directory of .txt documents to index (default: ./data).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_K}).",
    )
    parser.add_argument(
        "--retriever",
        choices=("baseline", "sections"),
        default="baseline",
        help=(
            "baseline: the provided 500-char splitter (default). "
            "sections: section-aware chunking from src/chunking.py."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Interactive Q&A loop, or a single answer with `--query`."""
    # Windows consoles are not always UTF-8; degrade rather than crash on the emoji.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        print(f"Error: data directory not found: {data_dir}", file=sys.stderr)
        return 2
    if not any(data_dir.glob("**/*.txt")):
        print(f"Error: no .txt documents in {data_dir}", file=sys.stderr)
        return 2
    if args.k < 1:
        print("Error: --k must be at least 1", file=sys.stderr)
        return 2

    build = build_section_knowledge_base if args.retriever == "sections" else build_knowledge_base
    vector_store = build(str(data_dir))

    print("Loading the language model (first run downloads ~1GB)...")
    llm = get_llm()
    print("  Done!\n")

    if args.query:
        print(format_result(ask_question(vector_store, llm, args.query, k=args.k)))
        return 0

    print("Ask a question about our services, pricing, or process. Type 'quit' to exit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break
        try:
            print(format_result(ask_question(vector_store, llm, question, k=args.k)))
        except Exception as error:  # keep the session alive rather than dumping a traceback
            print(f"Sorry, something went wrong: {error}", file=sys.stderr)

    print("Goodbye!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
