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

import argparse
import glob
import os
import sys
from typing import Any, Callable

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.knowledge_base import build_knowledge_base

# A local LLM: takes a prompt, returns [{"generated_text": ...}].
LLM = Callable[[str], list[dict[str, str]]]

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TOP_K = 3
NO_ANSWER = "I don't have enough information to answer that."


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
def ask_question(vector_store, llm: LLM, question: str, k: int = TOP_K) -> dict[str, Any]:
    """Retrieve relevant chunks and generate an answer.

    Args:
        vector_store: FAISS vector store from knowledge_base.py
        llm: Callable from get_llm()
        question: The user's question string
        k: How many chunks to retrieve

    Returns:
        dict with two keys:
            "answer"  -> str: the generated answer
            "sources" -> list[str]: the chunk texts that were retrieved

    Raises:
        ValueError: if the question is empty or only whitespace
    """
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    docs = vector_store.similarity_search(question, k=k)
    sources = [doc.page_content for doc in docs]
    if not sources:
        # Nothing retrieved: don't let the LLM invent an answer from thin air.
        return {"answer": NO_ANSWER, "sources": []}

    prompt = PROMPT_TEMPLATE.format(context="\n\n".join(sources), question=question)
    answer = llm(prompt)[0]["generated_text"].strip()

    return {"answer": answer or NO_ANSWER, "sources": sources}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 2: Complete the interactive loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXIT_COMMANDS = {"quit", "exit", "q"}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask questions about the agency's services, pricing, and process."
    )
    parser.add_argument(
        "--query",
        help="Ask a single question, print the answer, and exit (non-interactive).",
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Directory of .txt documents to build the knowledge base from.",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=TOP_K,
        help=f"Number of chunks to retrieve per question (default: {TOP_K}).",
    )
    return parser.parse_args(argv)


def _load_documents(data_dir: str):
    """Build the knowledge base, failing loudly if there's nothing to load."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if not glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True):
        raise FileNotFoundError(f"No .txt documents found in: {data_dir}")
    return build_knowledge_base(data_dir)


def format_result(result: dict[str, Any], preview_chars: int = 200) -> str:
    """Render an ask_question() result the way the CLI displays it."""
    lines = ["📄 Sources:"]
    for i, source in enumerate(result["sources"], start=1):
        preview = " ".join(source.split())
        if len(preview) > preview_chars:
            preview = preview[:preview_chars].rstrip() + "..."
        lines.append(f"  {i}. {preview}")
    lines.append("")
    lines.append(f"💬 Answer: {result['answer']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Interactive Q&A loop (or single-shot with --query)."""
    args = _parse_args(argv)

    # Windows consoles often default to cp1252, which can't encode the emoji.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

    try:
        vector_store = _load_documents(args.data_dir)
        llm = get_llm()
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    if args.query:
        try:
            print(format_result(ask_question(vector_store, llm, args.query, k=args.k)))
        except ValueError as exc:
            print(f"Error: {exc}")
            return 1
        return 0

    print("Ask about our services, pricing, or process. Type 'quit' to exit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if question.lower() in EXIT_COMMANDS:
            print("Goodbye!")
            return 0
        if not question:
            print("Please type a question, or 'quit' to exit.")
            continue

        try:
            result = ask_question(vector_store, llm, question, k=args.k)
        except Exception as exc:  # keep the session alive on a bad question
            print(f"Sorry, something went wrong: {exc}")
            continue

        print()
        print(format_result(result))


if __name__ == "__main__":
    raise SystemExit(main())
