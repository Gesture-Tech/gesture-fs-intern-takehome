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
import os
import sys
from typing import Any, Callable, Dict, List

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.knowledge_base import build_knowledge_base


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


NO_ANSWER = "I don't have enough information to answer that."
TOP_K = 3


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 1: Implement ask_question
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def ask_question(vector_store, llm: Callable[[str], List[Dict[str, str]]], question: str) -> dict:
    """Retrieve relevant chunks and generate an answer.

    Args:
        vector_store: FAISS vector store from knowledge_base.py
        llm: Callable from get_llm()
        question: The user's question string

    Returns:
        dict with two keys:
            "answer"  -> str: the generated answer
            "sources" -> list[str]: the chunk texts that were retrieved

    Raises:
        ValueError: If question is empty or whitespace only.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    question = question.strip()

    docs = vector_store.similarity_search(question, k=TOP_K)
    if not docs:
        return {"answer": NO_ANSWER, "sources": []}

    sources: List[str] = [doc.page_content for doc in docs]
    context = "\n\n".join(sources)

    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    result = llm(prompt)
    answer = result[0]["generated_text"].strip()

    return {"answer": answer or NO_ANSWER, "sources": sources}


def _preview(text: str, width: int = 100) -> str:
    """Collapse whitespace and truncate a chunk so sources stay readable."""
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def print_response(response: Dict[str, Any]) -> None:
    """Print retrieved sources followed by the generated answer."""
    print("\n Sources:")
    if not response["sources"]:
        print("  (none)")
    for i, source in enumerate(response["sources"], start=1):
        print(f"  {i}. {_preview(source)}")
    print(f"\n Answer: {response['answer']}\n")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 2: Complete the interactive loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def main() -> int:
    """Interactive Q&A loop over the agency knowledge base."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    parser = argparse.ArgumentParser(
        description="Ask questions about the agency's services, pricing, and process."
    )
    parser.add_argument(
        "--query",
        help="Answer a single question and exit instead of starting the REPL.",
    )
    args = parser.parse_args()

    print("Building knowledge base and loading model (first run downloads ~1.2GB)...")
    try:
        vector_store = build_knowledge_base(data_dir)
        llm = get_llm()
    except FileNotFoundError as exc:
        print(f"Could not load the agency documents: {exc}", file=sys.stderr)
        return 1

    if args.query:
        try:
            print_response(ask_question(vector_store, llm, args.query))
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    print("Ready. Ask a question, or type 'quit' to exit.\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            return 0

        if not question:
            print("Please enter a question.")
            continue

        try:
            print_response(ask_question(vector_store, llm, question))
        except Exception as exc:  # one bad turn shouldn't kill the session
            print(f"Something went wrong: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())