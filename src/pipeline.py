"""
Document Q&A Pipeline.

Answers client questions about the agency by retrieving the most relevant
chunks from the knowledge base built in knowledge_base.py and passing them
to a local LLM as grounding context.

Run from the repo root:

    python -m src.pipeline                      # interactive session
    python -m src.pipeline --query "..."        # single question, then exit
"""

import argparse
import os
import sys
from typing import Any, Callable, TypedDict

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.knowledge_base import build_knowledge_base


# A local LLM, as returned by get_llm(): prompt in, HuggingFace-style result out.
LLM = Callable[[str], list[dict[str, str]]]


class QAResult(TypedDict):
    """The answer to one question, plus the chunks it was grounded in."""

    answer: str
    sources: list[str]


# How many chunks to retrieve as context for each question.
TOP_K = 3

# Chunks run ~500 characters; printing three in full buries the answer.
SOURCE_PREVIEW_CHARS = 200

# What the user can type to leave the interactive loop.
EXIT_COMMANDS = frozenset({"quit", "exit"})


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


def ask_question(vector_store: Any, llm: LLM, question: str) -> QAResult:
    """Retrieve relevant chunks and generate an answer grounded in them.

    Args:
        vector_store: FAISS vector store from knowledge_base.py
        llm: Callable from get_llm()
        question: The user's question string

    Returns:
        dict with two keys:
            "answer"  -> str: the generated answer
            "sources" -> list[str]: the chunk texts that were retrieved

    Raises:
        ValueError: If the question is empty or only whitespace.
    """
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    docs = vector_store.similarity_search(question, k=TOP_K)
    sources = [doc.page_content for doc in docs]

    prompt = PROMPT_TEMPLATE.format(context="\n\n".join(sources), question=question)
    answer = llm(prompt)[0]["generated_text"].strip()

    return {"answer": answer, "sources": sources}


def print_result(result: QAResult) -> None:
    """Print the retrieved sources and the answer."""
    print("\n📄 Sources:")
    for number, source in enumerate(result["sources"], start=1):
        preview = " ".join(source.split())  # chunks contain newlines
        if len(preview) > SOURCE_PREVIEW_CHARS:
            preview = preview[:SOURCE_PREVIEW_CHARS].rstrip() + "..."
        print(f"  {number}. {preview}")

    print(f"\n💬 Answer: {result['answer']}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description=(
            "Ask questions about the agency's services, pricing, and process."
        ),
        epilog="With no arguments, starts an interactive session.",
    )
    parser.add_argument(
        "-q",
        "--query",
        help="Answer a single question and exit, instead of starting the loop.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """Answer a single --query, or run an interactive Q&A loop."""
    args = parse_args()
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    if not os.path.isdir(data_dir):
        sys.exit(f"Error: no data directory at {os.path.abspath(data_dir)}")

    try:
        vector_store = build_knowledge_base(data_dir)
    except Exception as exc:
        sys.exit(f"Error: could not build the knowledge base: {exc}")

    print("Loading the language model (first run downloads ~1GB)...")
    llm = get_llm()

    if args.query is not None:
        try:
            print_result(ask_question(vector_store, llm, args.query))
        except ValueError as exc:
            sys.exit(f"Error: {exc}")
        return

    print('\nAsk me anything about the agency. Type "quit" to exit.')
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if not question:
            continue
        if question.lower() in EXIT_COMMANDS:
            print("Goodbye!")
            return

        try:
            print_result(ask_question(vector_store, llm, question))
        except KeyboardInterrupt:
            print("\n(cancelled)")
        except Exception as exc:
            # One bad question shouldn't end the session.
            print(f"\nSorry, I couldn't answer that: {exc}")


if __name__ == "__main__":
    main()