"""
Document Q&A Pipeline — YOUR WORK GOES HERE.

The knowledge base (loading, chunking, vector store) is already built
for you in knowledge_base.py. Your job is to:

  1. Retrieve relevant chunks and generate an answer
  2. Wire it up into an interactive CLI

Useful docs:
  - Vector store search: https://python.langchain.com/docs/how_to/vectorstores/
  - HuggingFace pipelines: https://python.langchain.com/docs/integrations/llms/huggingface_pipelines/
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from typing import Any, Callable

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src import retrieval, ui
from src.knowledge_base import build_knowledge_base

LLM = Callable[[str], list[dict[str, str]]]
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Stands in for the context when nothing in the corpus is relevant.
NO_CONTEXT = "(no relevant documents were found)"


# ──────────────────────────────────────────────
# Provided: local LLM (no API key needed)
# ──────────────────────────────────────────────
def get_llm():
    """Return a callable local LLM using flan-t5-base.

    Downloads ~1GB on first run, then cached.
    Usage:
        llm = get_llm()
        result = llm("What color is the sky?")
        print(result[0]["generated_text"])  # "blue"
    """
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    def generate(prompt):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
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


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 1: Implement ask_question
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def ask_question(vector_store: Any, llm: LLM, question: str, k: int = 3) -> dict[str, Any]:
    """Retrieve relevant passages and generate an answer.

    Retrieval is not a plain top-k search. `retrieval.retrieve` searches
    wider, drops passages that are not competitive with the best match,
    expands each surviving chunk back to its full paragraph, and trims the
    result to fit the model's 512-token window. See src/retrieval.py.

    Args:
        vector_store: FAISS vector store from knowledge_base.py
        llm: Callable from get_llm()
        question: The user's question string
        k: How many passages to put in the context

    Returns:
        dict with:
            "answer"       -> str: the generated answer
            "sources"      -> list[str]: the passages used as context
            "source_files" -> list[str]: the file each passage came from
    """
    passages = retrieval.retrieve(vector_store, question, k)
    sources = [passage.text for passage in passages]
    source_files = [passage.source for passage in passages]

    # An empty context is what makes the template's "I don't have enough
    # information" branch reachable: nothing in the corpus was close enough.
    context = "\n\n".join(sources) if sources else NO_CONTEXT

    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    result = llm(prompt)
    answer = result[0]["generated_text"].strip()

    return {"answer": answer, "sources": sources, "source_files": source_files}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 2: Complete the interactive loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def answer_and_render(vector_store: Any, llm: LLM, question: str, k: int) -> None:
    """Answer one question and print sources + answer."""
    started = time.perf_counter()
    with ui.Spinner("searching the knowledge base"):
        result = ask_question(vector_store, llm, question, k=k)
    elapsed = time.perf_counter() - started

    ui.render_sources(result["sources"], result["source_files"])
    ui.render_answer(result["answer"], elapsed)


def validate_data_dir(data_dir: str) -> list[str]:
    """Return the .txt files in data_dir, or raise with a readable message."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data directory not found: {os.path.abspath(data_dir)}")
    files = glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True)
    if not files:
        raise FileNotFoundError(f"no .txt documents in {os.path.abspath(data_dir)}")
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Ask questions about the agency's services, pricing and process.",
    )
    parser.add_argument("-q", "--query", help="ask a single question, print the answer, exit")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="folder of .txt documents")
    parser.add_argument("-k", "--top-k", type=int, default=3, help="chunks to retrieve (default 3)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Interactive Q&A loop (or single-shot with --query)."""
    args = parse_args(argv)

    # Windows consoles default to cp1252 and choke on the box glyphs.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.top_k < 1:
        ui.error("--top-k must be at least 1")
        return 2

    try:
        files = validate_data_dir(args.data_dir)
    except FileNotFoundError as exc:
        ui.error(str(exc))
        return 1

    try:
        vector_store = build_knowledge_base(args.data_dir)
        llm = get_llm()
    except Exception as exc:  # model download failure, corrupt cache, out of memory...
        ui.error(f"could not start up: {exc}")
        return 1

    # Single-question mode: answer once and exit (useful for scripting).
    if args.query:
        if not args.query.strip():
            ui.error("--query cannot be empty")
            return 2
        answer_and_render(vector_store, llm, args.query.strip(), args.top_k)
        return 0

    chunk_count = getattr(getattr(vector_store, "index", None), "ntotal", len(files))
    ui.banner(chunk_count, len(files))

    while True:
        try:
            question = input(ui.prompt()).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            ui.farewell()
            return 0

        if question.lower() in {"quit", "exit"}:
            ui.farewell()
            return 0
        if not question:
            continue

        try:
            answer_and_render(vector_store, llm, question, args.top_k)
        except KeyboardInterrupt:
            print()
            ui.info("cancelled")
        except Exception as exc:  # keep the session alive on a bad generation
            ui.error(f"could not answer that: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
